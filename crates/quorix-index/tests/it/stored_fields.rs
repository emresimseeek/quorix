//! Integration tests for Section 7 `STORED_FIELDS`: codec-tagged LZ4/Zstd/None
//! block storage, batched sorted `read_batch` retrieval, corruption/security invariants, `.qseg`
//! v1.2 end-to-end wiring, chunked >64 KiB block-index loading, and `SimStorageIo` /
//! `NativeStorageIo` parity.

#![deny(unsafe_code)]

use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use bytes::Bytes;
use quorix_common::{
    BoxFuture, DlsFilter, EffectiveLiveDocs, FieldMaskingRule, FixedBitset, FlsPolicy,
    MaskingAlgorithm, QuorixError, QuorixResult, SecurityContext, SegmentUlid,
};
use quorix_index::{
    BLOCK_INDEX_ENTRY_LEN, BlockIndexEntry, CODEC_FLAG_LZ4, CODEC_FLAG_NONE, CODEC_FLAG_ZSTD,
    QSEG_SECTION_ALIGN, QsegReader, QsegWriter, SOURCE_CODEC_ABSENT, SOURCE_CODEC_RAW_UTF8,
    STORED_FIELDS_HEADER_LEN, SectionEntry, SectionKind, StoredCompressionCodec,
    StoredFieldsConfig, StoredFieldsHeader, StoredFieldsReader, StoredFieldsWriter, qseg_filename,
};
use quorix_storage::{
    AlignedBuf, AlignedBufPool, MmapSlice, OpenFlags, RandomReadWrite, SimStorageIo, StorageIo,
    SyncMode, crc32c,
};
use xxhash_rust::xxh3::xxh3_64;

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(val) => val,
        Poll::Pending => panic!("SimStorageIo futures always complete immediately"),
    }
}

fn sample_ulid(seed: u8) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    for (idx, slot) in bytes.iter_mut().enumerate() {
        *slot = seed.wrapping_add((idx as u8).wrapping_mul(11));
    }
    SegmentUlid::from_bytes(bytes)
}

#[derive(Debug, Default, Clone)]
struct RecordedOps {
    read_at_calls: usize,
    read_at_lens: Vec<usize>,
    read_batch_calls: usize,
    read_batch_offsets: Vec<Vec<u64>>,
    read_batch_lens: Vec<Vec<usize>>,
    mmap_calls: usize,
}

#[derive(Clone)]
struct RecordingFile<F> {
    inner: F,
    ops: Arc<Mutex<RecordedOps>>,
    truncate_next_read_to: Arc<Mutex<Option<usize>>>,
}

impl<F> RecordingFile<F> {
    fn new(inner: F, ops: Arc<Mutex<RecordedOps>>) -> Self {
        Self {
            inner,
            ops,
            truncate_next_read_to: Arc::new(Mutex::new(None)),
        }
    }

    fn with_truncated_batch_read(self, truncated_len: usize) -> Self {
        *self.truncate_next_read_to.lock().expect("truncate mutex") = Some(truncated_len);
        self
    }

    fn snapshot(&self) -> RecordedOps {
        self.ops.lock().expect("ops mutex").clone()
    }

    fn reset_ops(&self) {
        let mut g = self.ops.lock().expect("ops mutex");
        g.read_at_calls = 0;
        g.read_at_lens.clear();
        g.read_batch_calls = 0;
        g.read_batch_offsets.clear();
        g.read_batch_lens.clear();
    }
}

impl<F: RandomReadWrite> RandomReadWrite for RecordingFile<F> {
    async fn read_at(
        &self,
        offset: u64,
        len: usize,
        buf: AlignedBuf,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        {
            let mut g = self.ops.lock().expect("ops mutex");
            g.read_at_calls += 1;
            g.read_at_lens.push(len);
        }
        self.inner.read_at(offset, len, buf).await
    }

    async fn read_batch(
        &self,
        ops: Vec<(u64, usize, AlignedBuf)>,
    ) -> Vec<(QuorixResult<usize>, AlignedBuf)> {
        {
            let mut g = self.ops.lock().expect("ops mutex");
            g.read_batch_calls += 1;
            g.read_batch_offsets
                .push(ops.iter().map(|&(off, _, _)| off).collect());
            g.read_batch_lens
                .push(ops.iter().map(|&(_, len, _)| len).collect());
        }
        let mut res = self.inner.read_batch(ops).await;
        let trunc = self
            .truncate_next_read_to
            .lock()
            .expect("truncate mutex")
            .take();
        if let Some(limit) = trunc
            && let Some((Ok(n), buf)) = res.first_mut()
        {
            let clamped = (*n).min(limit);
            buf.set_len(clamped);
            *n = clamped;
        }
        res
    }

    async fn write_at(
        &self,
        offset: u64,
        buf: AlignedBuf,
        sync: SyncMode,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        self.inner.write_at(offset, buf, sync).await
    }

    async fn fsync(&self) -> QuorixResult<()> {
        self.inner.fsync().await
    }

    async fn len(&self) -> QuorixResult<u64> {
        self.inner.len().await
    }
}

#[derive(Clone)]
struct RecordingStorageIo<S> {
    inner: S,
    ops: Arc<Mutex<RecordedOps>>,
    mmap_calls: Arc<AtomicUsize>,
}

impl<S> RecordingStorageIo<S> {
    fn new(inner: S) -> Self {
        Self {
            inner,
            ops: Arc::new(Mutex::new(RecordedOps::default())),
            mmap_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn mmap_calls(&self) -> usize {
        self.mmap_calls.load(Ordering::Relaxed)
    }
}

impl<S: StorageIo> StorageIo for RecordingStorageIo<S> {
    type File = RecordingFile<S::File>;

    async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        let f = self.inner.open_direct(path, flags).await?;
        Ok(RecordingFile::new(f, Arc::clone(&self.ops)))
    }

    async fn open_buffered(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        let f = self.inner.open_buffered(path, flags).await?;
        Ok(RecordingFile::new(f, Arc::clone(&self.ops)))
    }

    async fn mmap_read_only(&self, path: &Path) -> QuorixResult<MmapSlice> {
        self.mmap_calls.fetch_add(1, Ordering::Relaxed);
        self.ops.lock().expect("ops mutex").mmap_calls += 1;
        self.inner.mmap_read_only(path).await
    }

    async fn preallocate_zeroed(&self, file: &Self::File, len: u64) -> QuorixResult<()> {
        self.inner.preallocate_zeroed(&file.inner, len).await
    }

    async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()> {
        self.inner.fsync_dir(dir).await
    }

    async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
        self.inner.atomic_rename(from, to).await
    }

    async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
        self.inner.read_dir(dir).await
    }

    async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
        self.inner.remove_file(path).await
    }
}

async fn write_bytes_to_sim(
    io: &SimStorageIo,
    path: &Path,
    bytes: &[u8],
    pool: &Arc<AlignedBufPool>,
) {
    let file = io
        .open_buffered(path, OpenFlags::create_truncate())
        .await
        .expect("open for write");
    let mut offset = 0usize;
    while offset < bytes.len() {
        let mut buf = pool.acquire((bytes.len() - offset).min(64 * 1024));
        let chunk = (bytes.len() - offset).min(buf.cap());
        buf.copy_from_slice(&bytes[offset..offset + chunk]);
        let (res, _) = file.write_at(offset as u64, buf, SyncMode::None).await;
        let written = res.expect("write chunk");
        assert_eq!(written, chunk);
        offset += written;
    }
    file.fsync().await.expect("fsync");
}

fn recompute_header_crc(section: &mut [u8]) {
    let crc = crc32c(&section[..32]);
    section[32..36].copy_from_slice(&crc.to_le_bytes());
}

fn rewrite_block_entry_hash(section: &mut [u8], block_idx: usize, entry: &BlockIndexEntry) {
    let off = STORED_FIELDS_HEADER_LEN + block_idx * BLOCK_INDEX_ENTRY_LEN;
    section[off..off + BLOCK_INDEX_ENTRY_LEN].copy_from_slice(&entry.to_le_bytes());
}

fn read_block_entry(section: &[u8], block_idx: usize) -> BlockIndexEntry {
    let off = STORED_FIELDS_HEADER_LEN + block_idx * BLOCK_INDEX_ENTRY_LEN;
    let raw: &[u8; BLOCK_INDEX_ENTRY_LEN] = section[off..off + BLOCK_INDEX_ENTRY_LEN]
        .try_into()
        .expect("entry slice");
    BlockIndexEntry::decode(raw)
}

fn make_padded_json_doc(doc_id: u32, payload_len: usize) -> Vec<u8> {
    let prefix = format!(r#"{{"id":{doc_id},"msg":""#);
    let suffix = r#""}"#;
    let fill_len = payload_len.saturating_sub(prefix.len() + suffix.len());
    let mut out = String::with_capacity(prefix.len() + fill_len + suffix.len());
    out.push_str(&prefix);
    for i in 0..fill_len {
        let ch = (b'a' + ((doc_id as usize + i) % 26) as u8) as char;
        out.push(ch);
    }
    out.push_str(suffix);
    out.into_bytes()
}

fn run_50_docs_10_blocks_case(
    codec: StoredCompressionCodec,
    target_block_bytes: usize,
    doc_len: usize,
) {
    let io = SimStorageIo::new();
    let rec_io = RecordingStorageIo::new(io.clone());
    let pool = AlignedBufPool::with_capacity(16);
    let sec = SecurityContext::unrestricted();

    let mut writer = StoredFieldsWriter::new(
        StoredFieldsConfig::default()
            .with_compression(codec)
            .with_target_block_bytes(target_block_bytes),
    )
    .expect("writer");

    let mut expected_docs = Vec::with_capacity(50);
    for id in 0..50u32 {
        let json = make_padded_json_doc(id, doc_len);
        assert_eq!(writer.append_raw_utf8(&json).expect("append"), id);
        expected_docs.push(json);
    }
    assert_eq!(writer.doc_count(), 50);
    assert_eq!(writer.block_count(), 10);

    let section_bytes = writer.finish().expect("finish");
    let path = Path::new("/stored_50x10.bin");

    block_on(async {
        write_bytes_to_sim(&io, path, &section_bytes, &pool).await;
        let file = rec_io
            .open_buffered(path, OpenFlags::read_only())
            .await
            .expect("open buffered");
        let reader =
            StoredFieldsReader::open(file, 0, section_bytes.len() as u64, Arc::clone(&pool))
                .await
                .expect("open reader");
        assert_eq!(reader.doc_count(), 50);
        assert_eq!(reader.block_count(), 10);
        assert_eq!(reader.compression(), codec);
        assert_eq!(rec_io.mmap_calls(), 0);

        // Reset open() read_at counters before verifying fetch phase.
        reader.file().reset_ops();

        // Unsorted request spanning all 10 blocks, with duplicates and out-of-range IDs.
        let requested = vec![
            49,
            3,
            999,
            17,
            0,
            22,
            49,
            11,
            35,
            29,
            41,
            50,
            7,
            13,
            25,
            39,
            45,
            5,
            19,
            u32::MAX,
            31,
            2,
            17,
            46,
            8,
        ];
        let (fetched, stats) = reader
            .fetch_stored_sources_with_stats(&requested, &sec)
            .await
            .expect("fetch");

        assert_eq!(stats.requested_docs, requested.len());
        assert_eq!(stats.read_batch_calls, 1);
        assert_eq!(stats.unique_blocks_read, 10);
        assert_eq!(stats.blocks_decompressed, 10);
        assert!(stats.compressed_bytes_read > 0);
        assert!(stats.uncompressed_bytes_decoded > 0);

        let snap = reader.file().snapshot();
        assert_eq!(snap.read_batch_calls, 1);
        assert_eq!(snap.read_batch_offsets.len(), 1);
        assert_eq!(snap.read_batch_offsets[0].len(), 10);
        for pair in snap.read_batch_offsets[0].windows(2) {
            assert!(
                pair[0] < pair[1],
                "read_batch offsets must be strictly ascending: {pair:?}"
            );
        }

        assert_eq!(fetched.len(), requested.len());
        for (idx, &doc_id) in requested.iter().enumerate() {
            if doc_id < 50 {
                assert_eq!(
                    fetched[idx].as_deref(),
                    Some(expected_docs[doc_id as usize].as_slice()),
                    "mismatch at caller slot {idx} (doc_id={doc_id})"
                );
            } else {
                assert_eq!(fetched[idx], None, "out-of-range doc_id={doc_id}");
            }
        }
        assert_eq!(rec_io.mmap_calls(), 0);
    });

    assert_eq!(pool.stats().checked_out, 0);
}

#[test]
fn stored_fields_50_docs_10_blocks_scattered_lz4_miri() {
    // 5 docs/block with small target so Miri runs fast while preserving exact 50/10 geometry.
    run_50_docs_10_blocks_case(StoredCompressionCodec::Lz4, 520, 120);
}

#[cfg(not(miri))]
#[test]
fn stored_fields_50_docs_10_blocks_default_64k_all_codecs() {
    // Each doc is 13,200B -> 4 docs = ~52.8 KiB (< 64 KiB), 5 docs = ~66.0 KiB (>= 64 KiB).
    for codec in [
        StoredCompressionCodec::None,
        StoredCompressionCodec::Lz4,
        StoredCompressionCodec::Zstd,
    ] {
        run_50_docs_10_blocks_case(
            codec,
            quorix_index::DEFAULT_STORED_BLOCK_TARGET_BYTES,
            13_200,
        );
    }
}

#[test]
fn stored_fields_codecs_missing_empty_utf8_and_oversized() {
    let io = SimStorageIo::new();
    let pool = AlignedBufPool::with_capacity(8);
    let sec = SecurityContext::unrestricted();

    // Verify qseg_codec_flag mapping.
    assert_eq!(
        StoredCompressionCodec::None.qseg_codec_flag(),
        CODEC_FLAG_NONE
    );
    assert_eq!(
        StoredCompressionCodec::Lz4.qseg_codec_flag(),
        CODEC_FLAG_LZ4
    );
    assert_eq!(
        StoredCompressionCodec::Zstd.qseg_codec_flag(),
        CODEC_FLAG_ZSTD
    );

    // 1. Empty 0-doc section.
    let empty_bytes = StoredFieldsWriter::with_defaults().finish().expect("empty");
    assert_eq!(empty_bytes.len(), STORED_FIELDS_HEADER_LEN);
    block_on(async {
        let p = Path::new("/empty.bin");
        write_bytes_to_sim(&io, p, &empty_bytes, &pool).await;
        let f = io
            .open_buffered(p, OpenFlags::read_only())
            .await
            .expect("open");
        let r = StoredFieldsReader::open(f, 0, empty_bytes.len() as u64, Arc::clone(&pool))
            .await
            .expect("reader");
        assert_eq!(r.doc_count(), 0);
        assert_eq!(r.block_count(), 0);
        let (out, stats) = r
            .fetch_stored_sources_with_stats(&[0, 1], &sec)
            .await
            .expect("fetch");
        assert_eq!(out, vec![None, None]);
        assert_eq!(stats.read_batch_calls, 0);
    });

    // 2. Multilingual UTF-8 (Turkish İ/ı/ş/ğ, emoji, CJK), empty raw JSON b"", missing None, oversized > 64 KiB.
    let oversized = make_padded_json_doc(4, 70 * 1024);
    let docs: Vec<Option<Vec<u8>>> = vec![
        Some(
            r#"{"tr":"İstanbul ılık şeker yağmur","emoji":"🦀🔥","cjk":"東京検索"}"#
                .as_bytes()
                .to_vec(),
        ),
        None,
        Some(Vec::new()), // present 0x01 with 0-byte payload => Some(Bytes::new())
        None,
        Some(oversized.clone()),
        Some(r#"{"tail":true}"#.as_bytes().to_vec()),
    ];

    let mut codecs = vec![StoredCompressionCodec::None, StoredCompressionCodec::Lz4];
    #[cfg(not(miri))]
    codecs.push(StoredCompressionCodec::Zstd);

    for codec in codecs {
        let mut w = StoredFieldsWriter::new(StoredFieldsConfig::default().with_compression(codec))
            .expect("writer");
        for (idx, doc) in docs.iter().enumerate() {
            let assigned = match doc {
                Some(raw) => w.append_raw_utf8(raw).expect("append raw"),
                None => w.append_missing().expect("append missing"),
            };
            assert_eq!(assigned, idx as u32);
        }
        // Oversized doc (70 KiB) isolates into its own block: [0..4], [4], [5].
        assert_eq!(w.block_count(), 3);
        let encoded = w.finish().expect("finish");

        block_on(async {
            let p = PathBuf::from(format!("/mixed_{}.bin", codec.name()));
            write_bytes_to_sim(&io, &p, &encoded, &pool).await;
            let f = io
                .open_buffered(&p, OpenFlags::read_only())
                .await
                .expect("open");
            let r = StoredFieldsReader::open(f, 0, encoded.len() as u64, Arc::clone(&pool))
                .await
                .expect("reader");

            // Empty request => 0 I/O.
            let (empty_res, empty_stats) = r
                .fetch_stored_sources_with_stats(&[], &sec)
                .await
                .expect("empty fetch");
            assert!(empty_res.is_empty());
            assert_eq!(empty_stats.read_batch_calls, 0);

            // All out-of-range => 0 I/O.
            let (oor_res, oor_stats) = r
                .fetch_stored_sources_with_stats(&[99, 100], &sec)
                .await
                .expect("oor fetch");
            assert_eq!(oor_res, vec![None, None]);
            assert_eq!(oor_stats.read_batch_calls, 0);

            // Full mixed fetch.
            let order = [5, 2, 1, 4, 0, 3, 2, 10];
            let (got, stats) = r
                .fetch_stored_sources_with_stats(&order, &sec)
                .await
                .expect("mixed fetch");
            assert_eq!(stats.read_batch_calls, 1);
            assert_eq!(stats.unique_blocks_read, 3);
            assert_eq!(stats.blocks_decompressed, 3);
            for (slot, &doc_id) in order.iter().enumerate() {
                let expected = docs
                    .get(doc_id as usize)
                    .and_then(|o| o.as_deref())
                    .map(Bytes::copy_from_slice);
                assert_eq!(got[slot], expected, "codec={codec}, doc_id={doc_id}");
            }
            // Specifically verify present empty payload vs absent None.
            assert_eq!(got[1], Some(Bytes::new()));
            assert_eq!(got[2], None);
        });
    }

    assert_eq!(pool.stats().checked_out, 0);
}

#[test]
fn stored_fields_qseg_end_to_end_and_wrong_section_kind() {
    let io = SimStorageIo::new();
    let rec_io = RecordingStorageIo::new(io.clone());
    let pool = AlignedBufPool::with_capacity(16);
    let sec = SecurityContext::unrestricted();
    let ulid = sample_ulid(7);
    let path = PathBuf::from(format!("/{}", qseg_filename(ulid)));

    let mut sf_writer = StoredFieldsWriter::new(
        StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::Lz4)
            .with_target_block_bytes(256),
    )
    .expect("sf writer");
    let mut expected = Vec::new();
    for i in 0..12u32 {
        let doc = make_padded_json_doc(i, 80);
        sf_writer.append_raw_utf8(&doc).expect("append");
        expected.push(doc);
    }

    let mut qseg = QsegWriter::new(ulid, 12)
        .expect("qseg writer")
        .with_codec_flags(StoredCompressionCodec::Lz4.qseg_codec_flag());
    qseg.add_section(SectionKind::Postings, vec![1, 2, 3, 4])
        .expect("postings");
    let added_docs = sf_writer
        .finish_into_qseg(&mut qseg)
        .expect("finish_into_qseg");
    assert_eq!(added_docs, 12);

    block_on(async {
        qseg.write_to_storage(&io, &pool, &path)
            .await
            .expect("write qseg");

        let qseg_reader = QsegReader::open_from_storage(&io, &path)
            .await
            .expect("open qseg");
        let entry = qseg_reader
            .section_entry(SectionKind::StoredFields)
            .expect("Section 7 entry");
        assert_eq!(entry.offset, 2 * QSEG_SECTION_ALIGN as u64);

        // Wrong SectionKind rejected before any I/O.
        let postings_entry = qseg_reader
            .section_entry(SectionKind::Postings)
            .expect("postings entry");
        let wrong_file = rec_io
            .open_buffered(&path, OpenFlags::read_only())
            .await
            .expect("open");
        let err =
            StoredFieldsReader::open_from_qseg_entry(wrong_file, postings_entry, Arc::clone(&pool))
                .await
                .err()
                .expect("wrong section kind must fail");
        assert!(matches!(err, QuorixError::IllegalArgument { .. }));

        // Open Section 7 cleanly via buffered I/O (zero mmap).
        let buffered = rec_io
            .open_buffered(&path, OpenFlags::read_only())
            .await
            .expect("open buffered");
        let reader = StoredFieldsReader::open_from_qseg_entry(buffered, entry, Arc::clone(&pool))
            .await
            .expect("open stored fields from qseg");
        assert_eq!(rec_io.mmap_calls(), 0);
        assert_eq!(reader.section_offset(), entry.offset);
        assert_eq!(reader.section_len(), entry.len);

        // Verify BoxFuture Send contract explicitly.
        let ids = [11u32, 0, 6, 3];
        let fut: BoxFuture<'_, QuorixResult<Vec<Option<Bytes>>>> =
            Box::pin(reader.fetch_stored_sources(&ids, &sec));
        let got = fut.await.expect("BoxFuture fetch");
        assert_eq!(got.len(), ids.len());
        for (slot, &doc_id) in ids.iter().enumerate() {
            assert_eq!(
                got[slot].as_deref(),
                Some(expected[doc_id as usize].as_slice())
            );
        }
        assert_eq!(rec_io.mmap_calls(), 0);
    });

    assert_eq!(pool.stats().checked_out, 0);
}

#[test]
fn stored_fields_security_fail_closed_and_effective_live_docs() {
    let io = SimStorageIo::new();
    let rec_io = RecordingStorageIo::new(io.clone());
    let pool = AlignedBufPool::with_capacity(8);

    // 4 blocks: block 0 = [0,1], block 1 = [2,3], block 2 = [4,5], block 3 = [6,7].
    let mut w = StoredFieldsWriter::new(
        StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::None)
            .with_target_block_bytes(100),
    )
    .expect("writer");
    let mut docs = Vec::new();
    for id in 0..8u32 {
        let json = make_padded_json_doc(id, 45);
        w.append_raw_utf8(&json).expect("append");
        docs.push(json);
    }
    assert_eq!(w.block_count(), 4);
    let bytes = w.finish().expect("finish");
    let path = Path::new("/sec.bin");

    block_on(async {
        write_bytes_to_sim(&io, path, &bytes, &pool).await;
        let file = rec_io
            .open_buffered(path, OpenFlags::read_only())
            .await
            .expect("open");
        let reader = StoredFieldsReader::open(file, 0, bytes.len() as u64, Arc::clone(&pool))
            .await
            .expect("reader");
        reader.file().reset_ops();

        let fls_inc =
            SecurityContext::unrestricted().with_fls(FlsPolicy::Include(vec!["title".to_owned()]));
        let fls_exc =
            SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["secret".to_owned()]));
        let masked = SecurityContext::unrestricted()
            .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Redact));
        let dls_sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
            expr_hash: 42,
            raw_query_json: r#"{"term":{"tenant":"a"}}"#.to_owned(),
            has_user_substitution: false,
        });

        for ctx in [&fls_inc, &fls_exc, &masked, &dls_sec] {
            let err = reader
                .fetch_stored_sources(&[0, 1], ctx)
                .await
                .expect_err("must deny raw _source");
            assert!(matches!(err, QuorixError::Forbidden { .. }), "got {err:?}");
            // Also denied on empty doc_ids.
            let err_empty = reader
                .fetch_stored_sources(&[], ctx)
                .await
                .expect_err("must deny even on empty doc_ids");
            assert!(matches!(err_empty, QuorixError::Forbidden { .. }));
        }

        let snap = reader.file().snapshot();
        assert_eq!(snap.read_at_calls, 0);
        assert_eq!(snap.read_batch_calls, 0);

        // Allow only docs 1 (block 0) and 6 (block 3). Blocks 1 and 2 must NOT be read.
        let mut live_bits = FixedBitset::new_empty(8);
        live_bits.set(1);
        live_bits.set(6);
        let live_docs = EffectiveLiveDocs::from_parts(8, Some(live_bits.as_view()), None);

        // Requesting only masked docs produces zero I/O.
        let (masked_only, zero_stats) = reader
            .fetch_stored_sources_filtered(&[2, 3, 4, 5], Some(&live_docs), &dls_sec)
            .await
            .expect("masked only");
        assert_eq!(masked_only, vec![None, None, None, None]);
        assert_eq!(zero_stats.read_batch_calls, 0);

        // Requesting mixed live + masked docs reads only blocks 0 and 3.
        let (mixed, stats) = reader
            .fetch_stored_sources_filtered(&[3, 6, 0, 1, 5], Some(&live_docs), &dls_sec)
            .await
            .expect("mixed filtered");
        assert_eq!(stats.read_batch_calls, 1);
        assert_eq!(stats.unique_blocks_read, 2);
        assert_eq!(mixed[0], None);
        assert_eq!(mixed[1].as_deref(), Some(docs[6].as_slice()));
        assert_eq!(mixed[2], None);
        assert_eq!(mixed[3].as_deref(), Some(docs[1].as_slice()));
        assert_eq!(mixed[4], None);
    });

    assert_eq!(pool.stats().checked_out, 0);
}

#[test]
fn stored_fields_corruption_and_bomb_rejection() {
    let io = SimStorageIo::new();
    let pool = AlignedBufPool::with_capacity(8);
    let sec = SecurityContext::unrestricted();

    let mut w = StoredFieldsWriter::new(
        StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::Lz4)
            .with_target_block_bytes(1024),
    )
    .expect("writer");
    let doc0 = make_padded_json_doc(0, 128);
    let doc1 = make_padded_json_doc(1, 128);
    w.append_raw_utf8(&doc0).expect("d0");
    w.append_raw_utf8(&doc1).expect("d1");
    let base_lz4 = w.finish().expect("finish lz4");

    block_on(async {
        // 1. Decompression bomb rejected at open_with_max_block_bytes.
        let entry0 = read_block_entry(&base_lz4, 0);
        let p = Path::new("/bomb.bin");
        write_bytes_to_sim(&io, p, &base_lz4, &pool).await;
        let f = io
            .open_buffered(p, OpenFlags::read_only())
            .await
            .expect("open");
        let err = StoredFieldsReader::open_with_max_block_bytes(
            f,
            0,
            base_lz4.len() as u64,
            Arc::clone(&pool),
            (entry0.uncompressed_len as usize) - 1,
        )
        .await
        .err()
        .expect("bomb must fail");
        assert!(matches!(err, QuorixError::StorageCorruption { .. }));

        // 2. Bad header CRC32C rejected at open.
        let mut bad_hdr = base_lz4.clone();
        bad_hdr[10] ^= 0xFF;
        let p = Path::new("/bad_hdr.bin");
        write_bytes_to_sim(&io, p, &bad_hdr, &pool).await;
        let f = io
            .open_buffered(p, OpenFlags::read_only())
            .await
            .expect("open");
        assert!(matches!(
            StoredFieldsReader::open(f, 0, bad_hdr.len() as u64, Arc::clone(&pool))
                .await
                .err(),
            Some(QuorixError::StorageCorruption { .. })
        ));

        // 3. Bit-flip in compressed block caught by XXH3-64 BEFORE decompression.
        let mut flipped = base_lz4.clone();
        let blk_start = entry0.block_offset as usize;
        flipped[blk_start] ^= 0x80;
        let p = Path::new("/bad_xxh3.bin");
        write_bytes_to_sim(&io, p, &flipped, &pool).await;
        let f = io
            .open_buffered(p, OpenFlags::read_only())
            .await
            .expect("open");
        let r = StoredFieldsReader::open(f, 0, flipped.len() as u64, Arc::clone(&pool))
            .await
            .expect("header/index still valid");
        let err = r
            .fetch_stored_sources(&[0], &sec)
            .await
            .expect_err("xxh3 must fail");
        assert!(
            matches!(err, QuorixError::StorageCorruption { ref reason, .. } if reason.contains("XXH3-64")),
            "expected XXH3-64 error, got {err:?}"
        );

        // 4. Corrupt LZ4 payload WITH recomputed XXH3-64 => DecompressionFailed.
        let mut bad_lz4 = base_lz4.clone();
        let garbage = vec![0xFFu8; entry0.compressed_len as usize];
        bad_lz4[blk_start..blk_start + garbage.len()].copy_from_slice(&garbage);
        let mut e = entry0;
        e.block_xxh3_64 = xxh3_64(&garbage);
        rewrite_block_entry_hash(&mut bad_lz4, 0, &e);
        let p = Path::new("/bad_lz4.bin");
        write_bytes_to_sim(&io, p, &bad_lz4, &pool).await;
        let f = io
            .open_buffered(p, OpenFlags::read_only())
            .await
            .expect("open");
        let r = StoredFieldsReader::open(f, 0, bad_lz4.len() as u64, Arc::clone(&pool))
            .await
            .expect("open");
        let err = r
            .fetch_stored_sources(&[0], &sec)
            .await
            .expect_err("bad lz4 must fail");
        assert!(
            matches!(err, QuorixError::StorageCorruption { ref reason, .. } if reason.contains("decompression failed")),
            "expected decompression error, got {err:?}"
        );

        // 5. Mismatched uncompressed_len WITH recomputed XXH3-64 => DecompressedLengthMismatch.
        let mut wrong_len = base_lz4.clone();
        let mut e = entry0;
        e.uncompressed_len += 10;
        rewrite_block_entry_hash(&mut wrong_len, 0, &e);
        let p = Path::new("/wrong_len.bin");
        write_bytes_to_sim(&io, p, &wrong_len, &pool).await;
        let f = io
            .open_buffered(p, OpenFlags::read_only())
            .await
            .expect("open");
        let r = StoredFieldsReader::open(f, 0, wrong_len.len() as u64, Arc::clone(&pool))
            .await
            .expect("open");
        let err = r
            .fetch_stored_sources(&[0], &sec)
            .await
            .expect_err("length mismatch must fail");
        assert!(
            matches!(err, QuorixError::StorageCorruption { ref reason, .. } if reason.contains("length mismatch")),
            "expected length mismatch error, got {err:?}"
        );

        // 6. Unknown source codec tag 0x02 inside valid uncompressed block.
        let mut bad_tag_block = Vec::new();
        for off in [0u32, 3] {
            bad_tag_block.extend_from_slice(&off.to_le_bytes());
        }
        bad_tag_block.extend_from_slice(&[0x02, b'a', b'b']);
        let header = StoredFieldsHeader::new(StoredCompressionCodec::None, 1, 1).expect("hdr");
        let e = BlockIndexEntry {
            first_doc_id: 0,
            doc_count: 1,
            block_offset: header.data_offset,
            compressed_len: bad_tag_block.len() as u32,
            uncompressed_len: bad_tag_block.len() as u32,
            block_xxh3_64: xxh3_64(&bad_tag_block),
        };
        let mut bad_tag_sec = Vec::new();
        bad_tag_sec.extend_from_slice(&header.to_le_bytes());
        bad_tag_sec.extend_from_slice(&e.to_le_bytes());
        bad_tag_sec.extend_from_slice(&bad_tag_block);
        let p = Path::new("/bad_tag.bin");
        write_bytes_to_sim(&io, p, &bad_tag_sec, &pool).await;
        let f = io
            .open_buffered(p, OpenFlags::read_only())
            .await
            .expect("open");
        let r = StoredFieldsReader::open(f, 0, bad_tag_sec.len() as u64, Arc::clone(&pool))
            .await
            .expect("open");
        let err = r
            .fetch_stored_sources(&[0], &sec)
            .await
            .expect_err("unknown source tag must fail");
        assert!(
            matches!(err, QuorixError::StorageCorruption { ref reason, .. } if reason.contains("0x02")),
            "expected unsupported source codec 0x02, got {err:?}"
        );

        // 7. Non-empty 0x00 absent tag payload.
        let mut bad_absent_block = Vec::new();
        for off in [0u32, 2] {
            bad_absent_block.extend_from_slice(&off.to_le_bytes());
        }
        bad_absent_block.extend_from_slice(&[SOURCE_CODEC_ABSENT, 0x42]);
        let e = BlockIndexEntry {
            first_doc_id: 0,
            doc_count: 1,
            block_offset: header.data_offset,
            compressed_len: bad_absent_block.len() as u32,
            uncompressed_len: bad_absent_block.len() as u32,
            block_xxh3_64: xxh3_64(&bad_absent_block),
        };
        let mut bad_absent_sec = Vec::new();
        bad_absent_sec.extend_from_slice(&header.to_le_bytes());
        bad_absent_sec.extend_from_slice(&e.to_le_bytes());
        bad_absent_sec.extend_from_slice(&bad_absent_block);
        let p = Path::new("/bad_absent.bin");
        write_bytes_to_sim(&io, p, &bad_absent_sec, &pool).await;
        let f = io
            .open_buffered(p, OpenFlags::read_only())
            .await
            .expect("open");
        let r = StoredFieldsReader::open(f, 0, bad_absent_sec.len() as u64, Arc::clone(&pool))
            .await
            .expect("open");
        assert!(matches!(
            r.fetch_stored_sources(&[0], &sec).await.err(),
            Some(QuorixError::StorageCorruption { .. })
        ));

        // 8. Truncated read_batch returns ShortRead (StorageCorruption) and leaks zero buffers.
        let p = Path::new("/trunc.bin");
        write_bytes_to_sim(&io, p, &base_lz4, &pool).await;
        let inner = io
            .open_buffered(p, OpenFlags::read_only())
            .await
            .expect("open");
        let rec = RecordingFile::new(inner, Arc::new(Mutex::new(RecordedOps::default())))
            .with_truncated_batch_read(4);
        let r = StoredFieldsReader::open(rec, 0, base_lz4.len() as u64, Arc::clone(&pool))
            .await
            .expect("open");
        let err = r
            .fetch_stored_sources(&[0], &sec)
            .await
            .expect_err("truncated read must fail");
        assert!(
            matches!(err, QuorixError::StorageCorruption { ref reason, .. } if reason.contains("short read")),
            "expected short read error, got {err:?}"
        );

        // 9. Corrupt header data_offset / section_len mismatch with valid CRC32C.
        let mut bad_bounds = base_lz4.clone();
        bad_bounds[24..32].copy_from_slice(&9999u64.to_le_bytes());
        recompute_header_crc(&mut bad_bounds);
        let p = Path::new("/bad_bounds.bin");
        write_bytes_to_sim(&io, p, &bad_bounds, &pool).await;
        let f = io
            .open_buffered(p, OpenFlags::read_only())
            .await
            .expect("open");
        assert!(matches!(
            StoredFieldsReader::open(f, 0, bad_bounds.len() as u64, Arc::clone(&pool))
                .await
                .err(),
            Some(QuorixError::StorageCorruption { .. })
        ));

        // 10. Non-empty 0x01 sanity check via unused constant lint avoidance.
        assert_eq!(SOURCE_CODEC_RAW_UTF8, 0x01);

        // 11. Fake SectionEntry with wrong kind.
        let wrong_entry = SectionEntry {
            kind: SectionKind::Norms.as_u32(),
            offset: 4096,
            len: 40,
            xxh3_64: 0,
        };
        let f = io
            .open_buffered(p, OpenFlags::read_only())
            .await
            .expect("open");
        assert!(matches!(
            StoredFieldsReader::open_from_qseg_entry(f, &wrong_entry, Arc::clone(&pool))
                .await
                .err(),
            Some(QuorixError::IllegalArgument { .. })
        ));
    });

    assert_eq!(pool.stats().checked_out, 0);
}

#[test]
fn stored_fields_chunked_block_index_loading_over_64k() {
    let io = SimStorageIo::new();
    let rec_io = RecordingStorageIo::new(io.clone());
    let pool = AlignedBufPool::with_capacity(16);
    let sec = SecurityContext::unrestricted();

    // 2,200 single-doc blocks => block index = 2,200 * 32 = 70,400 bytes (> 64 KiB).
    let block_count = 2_200u32;
    let mut w = StoredFieldsWriter::new(
        StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::None)
            .with_target_block_bytes(1),
    )
    .expect("writer");
    let mut expected = Vec::with_capacity(block_count as usize);
    for id in 0..block_count {
        let json = format!(r#"{{"i":{id}}}"#).into_bytes();
        w.append_raw_utf8(&json).expect("append");
        expected.push(json);
    }
    assert_eq!(w.block_count(), block_count);
    let bytes = w.finish().expect("finish");
    let path = Path::new("/chunked_index.bin");

    block_on(async {
        write_bytes_to_sim(&io, path, &bytes, &pool).await;
        let file = rec_io
            .open_buffered(path, OpenFlags::read_only())
            .await
            .expect("open");
        let reader = StoredFieldsReader::open(file, 0, bytes.len() as u64, Arc::clone(&pool))
            .await
            .expect("open chunked index");
        assert_eq!(reader.block_count(), block_count);
        let snap = reader.file().snapshot();
        assert!(
            snap.read_at_calls >= 3,
            "expected header + >=2 index chunks, got {}",
            snap.read_at_calls
        );
        for len in snap.read_at_lens {
            assert!(len <= 64 * 1024, "index read chunk exceeded 64 KiB: {len}");
        }

        let boundary_ids = [2199u32, 0, 2048, 2047, 1100];
        let (got, stats) = reader
            .fetch_stored_sources_with_stats(&boundary_ids, &sec)
            .await
            .expect("boundary fetch");
        assert_eq!(stats.read_batch_calls, 1);
        assert_eq!(stats.unique_blocks_read, boundary_ids.len());
        for (slot, &doc_id) in boundary_ids.iter().enumerate() {
            assert_eq!(
                got[slot].as_deref(),
                Some(expected[doc_id as usize].as_slice())
            );
        }
    });

    assert_eq!(pool.stats().checked_out, 0);
}

#[cfg(not(miri))]
#[tokio::test]
async fn stored_fields_native_storage_io_lz4_and_zstd_qseg_roundtrip() {
    use quorix_storage::{NativeStorageIo, ReactorConfig};

    let io = NativeStorageIo::new(ReactorConfig::default()).expect("native storage io");
    let pool = AlignedBufPool::with_capacity(16);
    let sec = SecurityContext::unrestricted();

    let tmp_dir = std::env::temp_dir().join(format!(
        "quorix_stored_fields_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

    let mut raw_sizes = Vec::new();
    let mut section_sizes = std::collections::BTreeMap::new();

    for (seed, codec) in [
        (1u8, StoredCompressionCodec::None),
        (2u8, StoredCompressionCodec::Lz4),
        (3u8, StoredCompressionCodec::Zstd),
    ] {
        let ulid = sample_ulid(seed);
        let path = tmp_dir.join(qseg_filename(ulid));

        let mut sf = StoredFieldsWriter::new(
            StoredFieldsConfig::default()
                .with_compression(codec)
                .with_target_block_bytes(16 * 1024),
        )
        .expect("writer");
        let mut expected = Vec::new();
        let mut total_raw = 0usize;
        for id in 0..40u32 {
            let json = format!(
                r#"{{"id":{id},"service":"quorix-search","env":"prod","payload":"{}"}}"#,
                "repetitive_log_message_".repeat(40)
            )
            .into_bytes();
            total_raw += json.len();
            sf.append_raw_utf8(&json).expect("append");
            expected.push(json);
        }
        raw_sizes.push(total_raw);

        let mut qseg = QsegWriter::new(ulid, 40)
            .expect("qseg")
            .with_codec_flags(codec.qseg_codec_flag());
        sf.finish_into_qseg(&mut qseg).expect("finish_into_qseg");
        qseg.write_to_storage(&io, &pool, &path)
            .await
            .expect("write qseg");

        let qr = QsegReader::open_from_storage(&io, &path)
            .await
            .expect("open qseg");
        let entry = qr
            .section_entry(SectionKind::StoredFields)
            .expect("section 7");
        section_sizes.insert(codec.name(), entry.len);

        let f = io
            .open_buffered(&path, OpenFlags::read_only())
            .await
            .expect("open buffered");
        let reader = StoredFieldsReader::open_from_qseg_entry(f, entry, Arc::clone(&pool))
            .await
            .expect("open stored fields");

        let req: Vec<u32> = (0..40u32).rev().collect();
        let (got, stats) = reader
            .fetch_stored_sources_with_stats(&req, &sec)
            .await
            .expect("fetch");
        assert_eq!(stats.read_batch_calls, 1);
        for (slot, &doc_id) in req.iter().enumerate() {
            assert_eq!(
                got[slot].as_deref(),
                Some(expected[doc_id as usize].as_slice())
            );
        }
    }

    let none_len = section_sizes["none"];
    let lz4_len = section_sizes["lz4"];
    let zstd_len = section_sizes["zstd"];
    assert!(
        lz4_len < none_len,
        "expected lz4 ({lz4_len}) < none ({none_len})"
    );
    assert!(
        zstd_len < none_len,
        "expected zstd ({zstd_len}) < none ({none_len})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert_eq!(pool.stats().checked_out, 0);
}

#[test]
fn stored_fields_zstd_dict_roundtrip_and_random_access() {
    use quorix_index::{
        DEFAULT_ZSTD_DICT_BLOCK_TARGET_BYTES, DEFAULT_ZSTD_DICT_LEVEL, QsegSegmentReader,
        SegmentReader,
    };

    let io = SimStorageIo::new();
    let pool = AlignedBufPool::with_capacity(16);
    let sec = SecurityContext::unrestricted();
    let ulid = sample_ulid(41);
    let path = PathBuf::from(format!("/{}", qseg_filename(ulid)));

    let doc_count = 600u32;
    let mut expected: Vec<Option<Vec<u8>>> = Vec::with_capacity(doc_count as usize);
    let mut writer = StoredFieldsWriter::new(
        StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::ZstdDict)
            .with_zstd_level(DEFAULT_ZSTD_DICT_LEVEL)
            .with_target_block_bytes(DEFAULT_ZSTD_DICT_BLOCK_TARGET_BYTES),
    )
    .expect("zstd_dict writer");

    for id in 0..doc_count {
        if id % 37 == 0 {
            writer.append_missing().expect("append missing");
            expected.push(None);
        } else {
            let json = format!(
                r#"{{"@timestamp":"2026-12-21T12:{:02}:{:02}Z","service":"quorix-ingest","region":"eu-central-1","env":"production","status":{},"latency_ms":{},"message":"processed batch request id={id} for tenant=acme-corp path=/api/v2/search/orders detail={}"}}"#,
                (id / 60) % 60,
                id % 60,
                if id % 5 == 0 { 500 } else { 200 },
                (id * 17) % 900,
                "order_item_payload_".repeat(20),
            )
            .into_bytes();
            writer.append_raw_utf8(&json).expect("append json");
            expected.push(Some(json));
        }
    }

    let raw_section = writer.finish().expect("finish zstd_dict section");
    let header = StoredFieldsHeader::decode_slice(
        &raw_section[..STORED_FIELDS_HEADER_LEN],
        raw_section.len() as u64,
    )
    .expect("decode zstd_dict header");
    assert_eq!(
        header.compression_codec(),
        Ok(StoredCompressionCodec::ZstdDict)
    );
    assert!(header.block_count > 1, "expected multiple 16 KiB blocks");

    let mut qseg_writer = QsegWriter::new(ulid, doc_count)
        .expect("qseg writer")
        .with_codec_flags(StoredCompressionCodec::ZstdDict.qseg_codec_flag());
    qseg_writer
        .add_section(SectionKind::StoredFields, raw_section)
        .expect("add section");
    let (bundle, _) = qseg_writer.to_bytes().expect("encode qseg");
    block_on(async {
        qseg_writer
            .write_to_storage(&io, &pool, &path)
            .await
            .expect("write qseg");
    });

    // Random-access order spanning all blocks via buffered StoredFieldsReader.
    let mut query_docs: Vec<u32> = (0..doc_count).map(|i| (i * 197) % doc_count).collect();
    query_docs.push(0);
    query_docs.push(doc_count - 1);

    block_on(async {
        let qr = QsegReader::open_from_storage(&io, &path)
            .await
            .expect("open qseg");
        let entry = qr
            .section_entry(SectionKind::StoredFields)
            .expect("section 7");
        let f = io
            .open_buffered(&path, OpenFlags::read_only())
            .await
            .expect("open read");
        let reader = StoredFieldsReader::open_from_qseg_entry(f, entry, Arc::clone(&pool))
            .await
            .expect("open stored fields reader");
        assert_eq!(reader.compression(), StoredCompressionCodec::ZstdDict);
        let (got, stats) = reader
            .fetch_stored_sources_with_stats(&query_docs, &sec)
            .await
            .expect("fetch");
        assert_eq!(stats.read_batch_calls, 1);
        for (slot, &doc_id) in query_docs.iter().enumerate() {
            assert_eq!(
                got[slot].as_deref(),
                expected[doc_id as usize].as_deref(),
                "mismatch for doc_id={doc_id}"
            );
        }

        // Also verify in-memory QSTF backend used by QsegSegmentReader::from_qseg.
        let qr_mem = Arc::new(QsegReader::open_bytes(bundle).expect("open mem"));
        let seg_reader = QsegSegmentReader::from_qseg(qr_mem, None, None).expect("seg reader");
        let got_mem = seg_reader
            .fetch_stored_sources(&query_docs[..64], &sec)
            .await
            .expect("fetch mem");
        for (slot, &doc_id) in query_docs[..64].iter().enumerate() {
            assert_eq!(
                got_mem[slot].as_deref(),
                expected[doc_id as usize].as_deref(),
                "in-memory mismatch for doc_id={doc_id}"
            );
        }
    });
    assert_eq!(pool.stats().checked_out, 0);
}

#[test]
fn stored_fields_zstd_dict_tiny_input_falls_back_to_plain_zstd() {
    let io = SimStorageIo::new();
    let pool = AlignedBufPool::with_capacity(8);
    let sec = SecurityContext::unrestricted();
    let ulid = sample_ulid(52);
    let path = PathBuf::from(format!("/{}", qseg_filename(ulid)));

    let mut writer = StoredFieldsWriter::new(
        StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::ZstdDict)
            .with_zstd_level(6)
            .with_target_block_bytes(16 * 1024),
    )
    .expect("writer");

    let mut expected = Vec::new();
    for id in 0..20u32 {
        let json = format!(r#"{{"id":{id},"msg":"small payload"}}"#).into_bytes();
        writer.append_raw_utf8(&json).expect("append");
        expected.push(json);
    }

    let raw_section = writer.finish().expect("finish tiny");
    let header = StoredFieldsHeader::decode_slice(
        &raw_section[..STORED_FIELDS_HEADER_LEN],
        raw_section.len() as u64,
    )
    .expect("decode header");
    assert_eq!(header.compression_codec(), Ok(StoredCompressionCodec::Zstd));

    let mut qseg_writer = QsegWriter::new(ulid, 20)
        .expect("qseg")
        .with_codec_flags(StoredCompressionCodec::Zstd.qseg_codec_flag());
    qseg_writer
        .add_section(SectionKind::StoredFields, raw_section)
        .expect("add section");

    block_on(async {
        qseg_writer
            .write_to_storage(&io, &pool, &path)
            .await
            .expect("write tiny qseg");

        let qr = QsegReader::open_from_storage(&io, &path)
            .await
            .expect("open qseg");
        let entry = qr.section_entry(SectionKind::StoredFields).expect("entry");
        let f_read = io
            .open_buffered(&path, OpenFlags::read_only())
            .await
            .expect("open read");
        let reader = StoredFieldsReader::open_from_qseg_entry(f_read, entry, Arc::clone(&pool))
            .await
            .expect("open sf");
        assert_eq!(reader.compression(), StoredCompressionCodec::Zstd);
        let ids: Vec<u32> = (0..20u32).collect();
        let got = reader
            .fetch_stored_sources(&ids, &sec)
            .await
            .expect("fetch");
        for (idx, exp) in expected.iter().enumerate() {
            assert_eq!(got[idx].as_deref(), Some(exp.as_slice()));
        }
    });
}

#[test]
fn stored_fields_merge_lz4_and_zstd_dict_inputs() {
    use quorix_index::{
        CompactionOptions, CompactionResult, LiveDocs, MergeSegmentInput, QsegSegmentReader,
        SegmentReader, compact_segments,
    };

    let sec = SecurityContext::unrestricted();
    let make_segment = |seed: u8, codec: StoredCompressionCodec, count: u32| {
        let ulid = sample_ulid(seed);
        let mut sf = StoredFieldsWriter::new(
            StoredFieldsConfig::default()
                .with_compression(codec)
                .with_zstd_level(6)
                .with_target_block_bytes(16 * 1024),
        )
        .expect("writer");
        let mut docs = Vec::with_capacity(count as usize);
        for id in 0..count {
            let json = format!(
                r#"{{"seg":{seed},"doc":{id},"service":"quorix-merge","env":"prod","payload":"{}"}}"#,
                "compressible_field_value_".repeat(12),
            )
            .into_bytes();
            sf.append_raw_utf8(&json).expect("append");
            docs.push(json);
        }
        let mut qseg = QsegWriter::new(ulid, count)
            .expect("qseg")
            .with_codec_flags(codec.qseg_codec_flag());
        sf.finish_into_qseg(&mut qseg).expect("finish sf");
        let (bytes, _) = qseg.into_bytes().expect("encode");
        let reader = Arc::new(QsegReader::open_bytes(bytes).expect("qr"));
        let live = LiveDocs::new_all_live(ulid, count).expect("live");
        (MergeSegmentInput::new(reader, live).expect("input"), docs)
    };

    let (lz4_input, lz4_docs) = make_segment(61, StoredCompressionCodec::Lz4, 50);
    let (dict_input, dict_docs) = make_segment(62, StoredCompressionCodec::ZstdDict, 800);

    // Confirm the second input actually used ZstdDict on disk.
    let dict_section = dict_input
        .qseg
        .section_bytes(SectionKind::StoredFields)
        .expect("dict section");
    let dict_hdr = StoredFieldsHeader::decode_slice(
        &dict_section[..STORED_FIELDS_HEADER_LEN],
        dict_section.len() as u64,
    )
    .expect("dict hdr");
    assert_eq!(
        dict_hdr.compression_codec(),
        Ok(StoredCompressionCodec::ZstdDict)
    );

    // Confirm the first (LZ4) input still reads cleanly on its own.
    let lz4_seg_reader =
        QsegSegmentReader::from_qseg(Arc::clone(&lz4_input.qseg), None, None).expect("lz4 seg");
    block_on(async {
        let got = lz4_seg_reader
            .fetch_stored_sources(&[0, 25, 49], &sec)
            .await
            .expect("lz4 fetch");
        assert_eq!(got[0].as_deref(), Some(lz4_docs[0].as_slice()));
        assert_eq!(got[1].as_deref(), Some(lz4_docs[25].as_slice()));
        assert_eq!(got[2].as_deref(), Some(lz4_docs[49].as_slice()));
    });

    // Merge LZ4 + ZstdDict using CompactionOptions::for_force_merge().
    let out_ulid = sample_ulid(63);
    let merged_bytes = match compact_segments(
        &[lz4_input, dict_input],
        out_ulid,
        &CompactionOptions::for_force_merge(),
    )
    .expect("compact")
    {
        CompactionResult::Merged {
            writer,
            live_doc_count,
            ..
        } => {
            assert_eq!(live_doc_count, 850);
            let (bytes, _) = writer.into_bytes().expect("encode merged");
            bytes
        }
        CompactionResult::AllDeleted { .. } => panic!("unexpected AllDeleted"),
    };

    let merged_qr = Arc::new(QsegReader::open_bytes(merged_bytes).expect("open"));
    let merged_section = merged_qr
        .section_bytes(SectionKind::StoredFields)
        .expect("merged section");
    let merged_hdr = StoredFieldsHeader::decode_slice(
        &merged_section[..STORED_FIELDS_HEADER_LEN],
        merged_section.len() as u64,
    )
    .expect("merged hdr");
    assert_eq!(
        merged_hdr.compression_codec(),
        Ok(StoredCompressionCodec::ZstdDict)
    );

    let merged_reader = QsegSegmentReader::from_qseg(merged_qr, None, None).expect("merged seg");
    let mut expected_all = lz4_docs;
    expected_all.extend(dict_docs);
    let probe: Vec<u32> = [0, 1, 49, 50, 123, 456, 849].to_vec();
    block_on(async {
        let got = merged_reader
            .fetch_stored_sources(&probe, &sec)
            .await
            .expect("merged fetch");
        for (slot, &doc_id) in probe.iter().enumerate() {
            assert_eq!(
                got[slot].as_deref(),
                Some(expected_all[doc_id as usize].as_slice()),
                "merged mismatch for doc_id={doc_id}"
            );
        }
    });
}

#[test]
fn stored_fields_background_merge_reuses_dominant_source_dictionary() {
    use quorix_index::{
        CompactionOptions, CompactionResult, LiveDocs, MergeSegmentInput, QsegSegmentReader,
        SegmentReader, ZSTD_DICT_HEADER_LEN, compact_segments,
    };

    let sec = SecurityContext::unrestricted();
    let make_segment = |seed: u8, count: u32| {
        let ulid = sample_ulid(seed);
        let mut sf =
            StoredFieldsWriter::new(StoredFieldsConfig::zstd_dict_merge()).expect("writer");
        let mut docs = Vec::with_capacity(count as usize);
        for id in 0..count {
            let json = format!(
                r#"{{"seg":{seed},"doc":{id},"service":"quorix-merge-{}","payload":"{}"}}"#,
                id % 17,
                "compressible_field_value_".repeat(12),
            )
            .into_bytes();
            sf.append_raw_utf8(&json).expect("append");
            docs.push(json);
        }
        let mut qseg = QsegWriter::new(ulid, count)
            .expect("qseg")
            .with_codec_flags(StoredCompressionCodec::ZstdDict.qseg_codec_flag());
        sf.finish_into_qseg(&mut qseg).expect("finish sf");
        let (bytes, _) = qseg.into_bytes().expect("encode");
        let reader = Arc::new(QsegReader::open_bytes(bytes).expect("qr"));
        let live = LiveDocs::new_all_live(ulid, count).expect("live");
        (MergeSegmentInput::new(reader, live).expect("input"), docs)
    };
    let dictionary_of = |qr: &QsegReader| -> Vec<u8> {
        let section = qr
            .section_bytes(SectionKind::StoredFields)
            .expect("section");
        let hdr = StoredFieldsHeader::decode_slice(
            &section[..STORED_FIELDS_HEADER_LEN],
            section.len() as u64,
        )
        .expect("hdr");
        assert_eq!(
            hdr.compression_codec(),
            Ok(StoredCompressionCodec::ZstdDict)
        );
        let at = hdr.data_offset as usize;
        let len = u32::from_le_bytes(section[at..at + 4].try_into().expect("len")) as usize;
        section[at + ZSTD_DICT_HEADER_LEN..at + ZSTD_DICT_HEADER_LEN + len].to_vec()
    };

    let (big_input, big_docs) = make_segment(71, 2_000);
    // Large enough to carry a dictionary of its own (the minimum is 256 KiB of raw bytes),
    // yet far below the dominant source in raw bytes.
    let (small_input, small_docs) = make_segment(72, 800);
    let big_dict = dictionary_of(&big_input.qseg);
    assert_ne!(big_dict, dictionary_of(&small_input.qseg));

    let merged_bytes = match compact_segments(
        &[small_input, big_input],
        sample_ulid(73),
        &CompactionOptions::default(),
    )
    .expect("compact")
    {
        CompactionResult::Merged { writer, .. } => writer.into_bytes().expect("encode").0,
        CompactionResult::AllDeleted { .. } => panic!("unexpected AllDeleted"),
    };
    let merged_qr = Arc::new(QsegReader::open_bytes(merged_bytes).expect("open"));
    assert_eq!(dictionary_of(&merged_qr), big_dict);

    let reader = QsegSegmentReader::from_qseg(Arc::clone(&merged_qr), None, None).expect("seg");
    assert_eq!(reader.stored_fields_dictionary_resident_bytes(), 0);
    let mut expected = small_docs;
    expected.extend(big_docs);
    let probe: Vec<u32> = vec![0, 799, 800, 1_234, 2_799];
    block_on(async {
        let got = reader
            .fetch_stored_sources(&probe, &sec)
            .await
            .expect("fetch");
        for (slot, &doc_id) in probe.iter().enumerate() {
            assert_eq!(
                got[slot].as_deref(),
                Some(expected[doc_id as usize].as_slice())
            );
        }
    });
    assert!(reader.stored_fields_dictionary_resident_bytes() > 0);
}

#[test]
fn stored_fields_zstd_dict_rejects_corrupt_varint_blocks() {
    use quorix_index::{
        BLOCK_INDEX_ENTRY_LEN, BlockIndexEntry, DEFAULT_ZSTD_DICT_BLOCK_TARGET_BYTES,
        DEFAULT_ZSTD_DICT_LEVEL, QsegSegmentReader, SegmentReader, ZSTD_DICT_HEADER_LEN,
    };

    let sec = SecurityContext::unrestricted();
    let pool = AlignedBufPool::with_capacity(8);
    let io = SimStorageIo::new();

    // Build a valid ZstdDict section first so we inherit a real dictionary blob.
    let mut writer = StoredFieldsWriter::new(
        StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::ZstdDict)
            .with_zstd_level(DEFAULT_ZSTD_DICT_LEVEL)
            .with_target_block_bytes(DEFAULT_ZSTD_DICT_BLOCK_TARGET_BYTES),
    )
    .expect("writer");
    for id in 0..600u32 {
        let json = format!(
            r#"{{"id":{id},"service":"quorix","env":"prod","payload":"{}"}}"#,
            "dict_corrupt_test_payload_".repeat(20),
        )
        .into_bytes();
        writer.append_raw_utf8(&json).expect("append");
    }
    let valid_section = writer.finish().expect("finish");
    let valid_hdr = StoredFieldsHeader::decode_slice(
        &valid_section[..STORED_FIELDS_HEADER_LEN],
        valid_section.len() as u64,
    )
    .expect("valid hdr");
    assert_eq!(
        valid_hdr.compression_codec(),
        Ok(StoredCompressionCodec::ZstdDict)
    );

    // Slice the existing [dict_header][dict_bytes] blob.
    let data_start = valid_hdr.data_offset as usize;
    let dict_len = u32::from_le_bytes(
        valid_section[data_start..data_start + 4]
            .try_into()
            .expect("dict len"),
    ) as usize;
    let dict_blob_end = data_start + ZSTD_DICT_HEADER_LEN + dict_len;
    let dict_blob = &valid_section[data_start..dict_blob_end];
    let dict_bytes = &valid_section[data_start + ZSTD_DICT_HEADER_LEN..dict_blob_end];

    let build_corrupt_section = |raw_block: &[u8], block_doc_count: u32| -> Vec<u8> {
        let compressed =
            zstd::bulk::Compressor::with_dictionary(DEFAULT_ZSTD_DICT_LEVEL, dict_bytes)
                .expect("compressor")
                .compress(raw_block)
                .expect("compress corrupt block");
        let hdr = StoredFieldsHeader::new(StoredCompressionCodec::ZstdDict, block_doc_count, 1)
            .expect("hdr");
        let block_offset = hdr.data_offset + dict_blob.len() as u64;
        let entry = BlockIndexEntry {
            first_doc_id: 0,
            doc_count: block_doc_count,
            block_offset,
            compressed_len: compressed.len() as u32,
            uncompressed_len: raw_block.len() as u32,
            block_xxh3_64: xxhash_rust::xxh3::xxh3_64(&compressed),
        };
        let mut out = Vec::with_capacity(
            STORED_FIELDS_HEADER_LEN + BLOCK_INDEX_ENTRY_LEN + dict_blob.len() + compressed.len(),
        );
        out.extend_from_slice(&hdr.to_le_bytes());
        out.extend_from_slice(&entry.to_le_bytes());
        out.extend_from_slice(dict_blob);
        out.extend_from_slice(&compressed);
        out
    };

    // Case 1: truncated length varint (continuation bit set at EOF).
    let truncated_section = build_corrupt_section(&[0x80u8, 0x80], 1);
    // Case 2: varint record length overflows the remaining block payload.
    let overflow_section = build_corrupt_section(&[0x10u8, 0x01, b'a'], 1);

    for (idx, (label, section)) in [
        ("truncated_varint", truncated_section),
        ("overflowing_length", overflow_section),
    ]
    .into_iter()
    .enumerate()
    {
        let ulid = sample_ulid(70 + idx as u8);
        let path = PathBuf::from(format!("/{}", qseg_filename(ulid)));
        let mut qseg_writer = QsegWriter::new(ulid, 1)
            .expect("qseg")
            .with_codec_flags(StoredCompressionCodec::ZstdDict.qseg_codec_flag());
        qseg_writer
            .add_section(SectionKind::StoredFields, section)
            .expect("add section");
        let (bundle, _) = qseg_writer.to_bytes().expect("encode");

        block_on(async {
            qseg_writer
                .write_to_storage(&io, &pool, &path)
                .await
                .expect("write");
            let qr = QsegReader::open_from_storage(&io, &path)
                .await
                .expect("open");
            let entry = qr.section_entry(SectionKind::StoredFields).expect("entry");
            let f = io
                .open_buffered(&path, OpenFlags::read_only())
                .await
                .expect("open read");
            let reader = StoredFieldsReader::open_from_qseg_entry(f, entry, Arc::clone(&pool))
                .await
                .expect("open sf reader");
            assert!(
                reader.fetch_stored_sources(&[0], &sec).await.is_err(),
                "StoredFieldsReader must reject {label}"
            );

            let qr_mem = Arc::new(QsegReader::open_bytes(bundle).expect("open mem"));
            let seg_reader = QsegSegmentReader::from_qseg(qr_mem, None, None).expect("seg reader");
            assert!(
                seg_reader.fetch_stored_sources(&[0], &sec).await.is_err(),
                "QsegSegmentReader must reject {label}"
            );
        });
    }
}

/// Deterministic pseudo-random JSON documents that compress differently per document.
fn varied_docs(count: u32, seed: u64) -> Vec<Vec<u8>> {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as u32
    };
    (0..count)
        .map(|id| {
            let words: Vec<String> = (0..(8 + next() % 24))
                .map(|_| format!("w{:x}", next() % 4096))
                .collect();
            format!(
                r#"{{"id":{id},"name":"item-{}","tags":["a{}","b{}"],"text":"{}"}}"#,
                next() % 1000,
                next() % 50,
                next() % 50,
                words.join(" ")
            )
            .into_bytes()
        })
        .collect()
}

#[test]
fn stored_fields_parallel_block_compression_is_byte_identical() {
    use quorix_index::ThreadBudget;

    let docs = varied_docs(6_000, 0x5eed);
    for codec in [
        StoredCompressionCodec::ZstdDict,
        StoredCompressionCodec::Zstd,
    ] {
        // Small training window so blocks after the training point go through the staged
        // (trained / plain) path as well as the buffered-drain path.
        let config = StoredFieldsConfig::default()
            .with_compression(codec)
            .with_zstd_level(6)
            .with_target_block_bytes(2 * 1024)
            .with_zstd_dict_min_raw_bytes(32 * 1024)
            .with_zstd_dict_training_bytes(128 * 1024);
        let build = |budget: Option<Arc<ThreadBudget>>| {
            let mut writer = StoredFieldsWriter::new(config).expect("writer");
            if let Some(budget) = budget {
                writer.set_thread_budget(budget);
            }
            for (idx, doc) in docs.iter().enumerate() {
                if idx % 97 == 0 {
                    writer.append_missing().expect("missing");
                } else {
                    writer.append_raw_utf8(doc).expect("append");
                }
            }
            writer.finish().expect("finish")
        };
        let sequential = build(None);
        assert_eq!(
            build(Some(Arc::new(ThreadBudget::from_parallelism(1)))),
            sequential
        );
        for parallelism in [2, 3, 8] {
            assert_eq!(
                build(Some(Arc::new(ThreadBudget::from_parallelism(parallelism)))),
                sequential,
                "{codec:?} with {parallelism} workers changed the section bytes"
            );
        }
    }
}

#[test]
fn stored_fields_encoded_record_runs_match_per_document_appends() {
    let docs = varied_docs(1_500, 0xfeed);
    let mut payload = Vec::new();
    let mut offsets = vec![0u32];
    for (idx, doc) in docs.iter().enumerate() {
        if idx % 11 == 0 {
            payload.push(SOURCE_CODEC_ABSENT);
        } else {
            payload.push(SOURCE_CODEC_RAW_UTF8);
            payload.extend_from_slice(doc);
        }
        offsets.push(payload.len() as u32);
    }

    for codec in [
        StoredCompressionCodec::Lz4,
        StoredCompressionCodec::ZstdDict,
    ] {
        let config = StoredFieldsConfig::default()
            .with_compression(codec)
            .with_target_block_bytes(1024)
            .with_max_uncompressed_block_bytes(4096)
            .with_zstd_dict_min_raw_bytes(16 * 1024);
        let mut expected = StoredFieldsWriter::new(config).expect("writer");
        for window in offsets.windows(2) {
            let record = &payload[window[0] as usize..window[1] as usize];
            if record[0] == SOURCE_CODEC_ABSENT {
                expected.append_missing().expect("missing");
            } else {
                expected.append_raw_utf8(&record[1..]).expect("append");
            }
        }
        let expected = expected.finish().expect("finish expected");

        for run_len in [1usize, 7, 64, 5_000] {
            let mut writer = StoredFieldsWriter::new(config).expect("writer");
            let mut start = 0usize;
            while start + 1 < offsets.len() {
                let end = (start + run_len).min(offsets.len() - 1);
                writer
                    .append_encoded_records(&payload, &offsets[start..=end])
                    .expect("run");
                start = end;
            }
            assert_eq!(writer.doc_count(), docs.len() as u32);
            assert_eq!(
                writer.finish().expect("finish run"),
                expected,
                "{codec:?} runs of {run_len} differ from per-document appends"
            );
        }
    }

    let mut writer = StoredFieldsWriter::with_defaults();
    assert!(
        writer
            .append_encoded_records(&[0x07, 1, 2], &[0, 3])
            .is_err(),
        "unknown source tag must be rejected"
    );
    assert!(
        writer
            .append_encoded_records(&[SOURCE_CODEC_ABSENT, 9], &[0, 2])
            .is_err(),
        "absent record with trailing bytes must be rejected"
    );
    assert!(
        writer.append_encoded_records(&[1, 2], &[0, 5]).is_err(),
        "offsets beyond the payload must be rejected"
    );
}

#[test]
fn stored_fields_merge_reuses_blocks_of_a_shared_dictionary() {
    use quorix_index::{
        CompactionOptions, CompactionResult, LiveDocs, MergeSegmentInput, QsegSegmentReader,
        SegmentReader, compact_segments,
    };

    let sec = SecurityContext::unrestricted();
    let docs = varied_docs(2_000, 0xd1c7);
    let ulid = sample_ulid(71);
    // Written the way a background merge writes, so no block is undersized for the merge and
    // an unchanged block copies as is.
    let config = StoredFieldsConfig::zstd_dict_merge();
    let mut sf = StoredFieldsWriter::new(config).expect("writer");
    for doc in &docs {
        sf.append_raw_utf8(doc).expect("append");
    }
    let mut qseg = QsegWriter::new(ulid, docs.len() as u32)
        .expect("qseg")
        .with_codec_flags(StoredCompressionCodec::ZstdDict.qseg_codec_flag());
    sf.finish_into_qseg(&mut qseg).expect("finish sf");
    let (bytes, _) = qseg.into_bytes().expect("encode");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("reader"));
    let input_section = reader
        .section_bytes(SectionKind::StoredFields)
        .expect("input section")
        .to_vec();
    let header = StoredFieldsHeader::decode_slice(
        &input_section[..STORED_FIELDS_HEADER_LEN],
        input_section.len() as u64,
    )
    .expect("input header");
    assert_eq!(
        header.compression_codec(),
        Ok(StoredCompressionCodec::ZstdDict)
    );

    let merge = |deleted: &[u32], parallelism: usize| {
        let mut live = LiveDocs::new_all_live(ulid, docs.len() as u32).expect("live");
        live.delete_many(deleted.iter().copied()).expect("delete");
        let input = MergeSegmentInput::new(Arc::clone(&reader), live).expect("input");
        let options = CompactionOptions::default().with_merge_parallelism(parallelism);
        match compact_segments(&[input], sample_ulid(72), &options).expect("compact") {
            CompactionResult::Merged { writer, .. } => writer.into_bytes().expect("merged bytes").0,
            CompactionResult::AllDeleted { .. } => panic!("unexpected AllDeleted"),
        }
    };

    // Nothing deleted: every block is copied compressed and the whole section is unchanged.
    let untouched = Arc::new(QsegReader::open_bytes(merge(&[], 4)).expect("open untouched"));
    assert_eq!(
        untouched
            .section_bytes(SectionKind::StoredFields)
            .expect("merged section"),
        input_section.as_slice()
    );

    // Deletes force some blocks through decode and re-compression with the same dictionary.
    let deleted: Vec<u32> = (0..docs.len() as u32).filter(|d| d % 7 == 3).collect();
    let sequential = merge(&deleted, 1);
    assert_eq!(
        merge(&deleted, 4),
        sequential,
        "parallelism changed the merged bytes"
    );
    let merged = Arc::new(QsegReader::open_bytes(sequential).expect("open merged"));
    let merged_section = merged
        .section_bytes(SectionKind::StoredFields)
        .expect("merged section");
    let merged_header = StoredFieldsHeader::decode_slice(
        &merged_section[..STORED_FIELDS_HEADER_LEN],
        merged_section.len() as u64,
    )
    .expect("merged header");
    assert_eq!(
        merged_header.compression_codec(),
        Ok(StoredCompressionCodec::ZstdDict)
    );
    let dict_start = merged_header.data_offset as usize;
    let input_dict_start = header.data_offset as usize;
    let dict_len = u32::from_le_bytes(
        input_section[input_dict_start..input_dict_start + 4]
            .try_into()
            .expect("dict length"),
    ) as usize;
    assert_eq!(
        &merged_section[dict_start..dict_start + 12 + dict_len],
        &input_section[input_dict_start..input_dict_start + 12 + dict_len],
        "the shared dictionary must be kept"
    );

    let live_ids: Vec<u32> = (0..docs.len() as u32).filter(|d| d % 7 != 3).collect();
    let seg = QsegSegmentReader::from_qseg(merged, None, None).expect("merged reader");
    block_on(async {
        let probe: Vec<u32> = (0..live_ids.len() as u32).collect();
        let got = seg.fetch_stored_sources(&probe, &sec).await.expect("fetch");
        for (new_id, old_id) in live_ids.iter().enumerate() {
            assert_eq!(
                got[new_id].as_deref(),
                Some(docs[*old_id as usize].as_slice()),
                "merged doc {new_id} must be source doc {old_id}"
            );
        }
    });
}

/// Documents drawn from a fixed 3000-word vocabulary: little redundancy inside one 16 KiB block,
/// a lot across the segment, so a shared dictionary pays.
fn vocabulary_docs(count: u32, seed: u64) -> Vec<Vec<u8>> {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as u32
    };
    let vocabulary: Vec<String> = (0..3000)
        .map(|_| {
            (0..9)
                .map(|_| char::from(b'a' + (next() % 26) as u8))
                .collect()
        })
        .collect();
    (0..count)
        .map(|id| {
            let words: Vec<&str> = (0..25)
                .map(|_| vocabulary[(next() % 3000) as usize].as_str())
                .collect();
            format!(r#"{{"id":{id},"body":"{}"}}"#, words.join(" ")).into_bytes()
        })
        .collect()
}

fn write_section(config: StoredFieldsConfig, docs: &[Vec<u8>]) -> Vec<u8> {
    let mut writer = StoredFieldsWriter::new(config).expect("writer");
    for doc in docs {
        writer.append_raw_utf8(doc).expect("append");
    }
    writer.finish().expect("finish")
}

fn section_codec(section: &[u8]) -> StoredCompressionCodec {
    StoredFieldsHeader::decode_slice(&section[..STORED_FIELDS_HEADER_LEN], section.len() as u64)
        .expect("header")
        .compression_codec()
        .expect("codec")
}

fn segment_reader_for_section(
    seed: u8,
    codec: StoredCompressionCodec,
    doc_count: u32,
    section: Vec<u8>,
) -> Arc<QsegReader> {
    let mut qseg = QsegWriter::new(sample_ulid(seed), doc_count)
        .expect("qseg")
        .with_codec_flags(codec.qseg_codec_flag());
    qseg.add_section(SectionKind::StoredFields, section)
        .expect("add section");
    let (bytes, _) = qseg.into_bytes().expect("encode");
    Arc::new(QsegReader::open_bytes(bytes).expect("open"))
}

#[test]
fn stored_fields_lz4_dict_roundtrip_with_small_blocks() {
    use quorix_index::{QsegSegmentReader, SegmentReader};

    let sec = SecurityContext::unrestricted();
    let docs = vocabulary_docs(9_000, 0xc0ffee);
    let section = write_section(StoredFieldsConfig::lz4_dict(), &docs);
    assert_eq!(section_codec(&section), StoredCompressionCodec::Lz4Dict);

    let plain = write_section(
        StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::Lz4)
            .with_target_block_bytes(16 * 1024),
        &docs,
    );
    assert!(
        section.len() < plain.len(),
        "dictionary section ({}) must be smaller than plain 16 KiB LZ4 ({})",
        section.len(),
        plain.len()
    );

    let header = StoredFieldsHeader::decode_slice(
        &section[..STORED_FIELDS_HEADER_LEN],
        section.len() as u64,
    )
    .expect("header");
    for idx in 0..header.block_count as usize {
        let entry = read_block_entry(&section, idx);
        assert!(
            entry.uncompressed_len <= 17 * 1024,
            "block {idx} holds {} bytes",
            entry.uncompressed_len
        );
    }

    // In-memory backend: scattered, duplicated and block-sharing requests.
    let reader = segment_reader_for_section(
        81,
        StoredCompressionCodec::Lz4Dict,
        docs.len() as u32,
        section.clone(),
    );
    let seg = QsegSegmentReader::from_qseg(reader, None, None).expect("segment reader");
    let probe: Vec<u32> = (0..docs.len() as u32)
        .map(|i| (i * 211) % docs.len() as u32)
        .chain([0, 0, 8_999, 4_500, 4_501])
        .collect();
    block_on(async {
        for _ in 0..2 {
            // The second pass runs with every touched block already verified.
            let got = seg.fetch_stored_sources(&probe, &sec).await.expect("fetch");
            for (slot, &doc_id) in probe.iter().enumerate() {
                assert_eq!(got[slot].as_deref(), Some(docs[doc_id as usize].as_slice()));
            }
        }
    });

    // Buffered backend over a storage file.
    let io = SimStorageIo::new();
    let pool = AlignedBufPool::with_capacity(16);
    let path = Path::new("/lz4_dict_section.bin");
    block_on(async {
        write_bytes_to_sim(&io, path, &section, &pool).await;
        let file = io
            .open_buffered(path, OpenFlags::read_only())
            .await
            .expect("open buffered");
        let reader = StoredFieldsReader::open(file, 0, section.len() as u64, Arc::clone(&pool))
            .await
            .expect("open reader");
        assert_eq!(reader.compression(), StoredCompressionCodec::Lz4Dict);
        let ids: Vec<u32> = (0..docs.len() as u32).step_by(7).collect();
        let (got, _) = reader
            .fetch_stored_sources_with_stats(&ids, &sec)
            .await
            .expect("fetch");
        for (slot, &doc_id) in ids.iter().enumerate() {
            assert_eq!(got[slot].as_deref(), Some(docs[doc_id as usize].as_slice()));
        }
    });
}

#[test]
fn stored_fields_lz4_dict_small_segment_is_plain_lz4() {
    use quorix_index::{QsegSegmentReader, SegmentReader};

    let sec = SecurityContext::unrestricted();
    let docs = vocabulary_docs(300, 0xabc);
    let section = write_section(StoredFieldsConfig::lz4_dict(), &docs);
    assert_eq!(section_codec(&section), StoredCompressionCodec::Lz4);
    let plain = write_section(
        StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::Lz4)
            .with_target_block_bytes(16 * 1024),
        &docs,
    );
    assert_eq!(section, plain, "no dictionary, no extra bytes");

    let reader =
        segment_reader_for_section(82, StoredCompressionCodec::Lz4, docs.len() as u32, section);
    let seg = QsegSegmentReader::from_qseg(reader, None, None).expect("segment reader");
    block_on(async {
        let ids: Vec<u32> = (0..docs.len() as u32).collect();
        let got = seg.fetch_stored_sources(&ids, &sec).await.expect("fetch");
        for (slot, doc) in docs.iter().enumerate() {
            assert_eq!(got[slot].as_deref(), Some(doc.as_slice()));
        }
    });
}

#[test]
fn stored_fields_lz4_dict_never_enlarges_incompressible_segments() {
    let mut state = 0x9e37_79b9_u64;
    let docs: Vec<Vec<u8>> = (0..6_000u32)
        .map(|id| {
            let hex: String = (0..300)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    char::from(b"0123456789abcdef"[((state >> 60) & 15) as usize])
                })
                .collect();
            format!(r#"{{"id":{id},"h":"{hex}"}}"#).into_bytes()
        })
        .collect();
    let section = write_section(StoredFieldsConfig::lz4_dict(), &docs);
    let plain = write_section(
        StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::Lz4)
            .with_target_block_bytes(16 * 1024),
        &docs,
    );
    assert!(
        section.len() <= plain.len(),
        "the dictionary must never make a segment bigger"
    );
}

#[test]
fn stored_fields_lz4_dict_corrupt_dictionary_and_block_are_rejected() {
    use quorix_index::{QsegSegmentReader, SegmentReader, ZSTD_DICT_HEADER_LEN};

    let sec = SecurityContext::unrestricted();
    let docs = vocabulary_docs(9_000, 0xbeef);
    let section = write_section(StoredFieldsConfig::lz4_dict(), &docs);
    assert_eq!(section_codec(&section), StoredCompressionCodec::Lz4Dict);
    let header = StoredFieldsHeader::decode_slice(
        &section[..STORED_FIELDS_HEADER_LEN],
        section.len() as u64,
    )
    .expect("header");

    // A flipped dictionary byte fails the dictionary checksum when the segment is opened.
    let mut bad_dict = section.clone();
    bad_dict[header.data_offset as usize + ZSTD_DICT_HEADER_LEN + 5] ^= 0xFF;
    let reader = segment_reader_for_section(
        83,
        StoredCompressionCodec::Lz4Dict,
        docs.len() as u32,
        bad_dict,
    );
    assert!(QsegSegmentReader::from_qseg(reader, None, None).is_err());

    // A flipped block byte fails the block checksum on the first fetch, and again on a retry.
    let target_block = 5usize;
    let entry = read_block_entry(&section, target_block);
    let mut bad_block = section.clone();
    bad_block[entry.block_offset as usize + 1] ^= 0xFF;
    let reader = segment_reader_for_section(
        84,
        StoredCompressionCodec::Lz4Dict,
        docs.len() as u32,
        bad_block,
    );
    let seg = QsegSegmentReader::from_qseg(reader, None, None).expect("open with a bad block");
    block_on(async {
        for _ in 0..2 {
            let err = seg
                .fetch_stored_sources(&[entry.first_doc_id], &sec)
                .await
                .expect_err("corrupt block");
            assert!(matches!(err, QuorixError::StorageCorruption { .. }));
        }
        let ok = seg
            .fetch_stored_sources(&[0], &sec)
            .await
            .expect("other blocks stay readable");
        assert_eq!(ok[0].as_deref(), Some(docs[0].as_slice()));
    });
}

#[test]
fn stored_fields_merge_old_lz4_and_lz4_dict_inputs() {
    use quorix_index::{
        CompactionOptions, CompactionResult, LiveDocs, MergeSegmentInput, QsegSegmentReader,
        SegmentReader, compact_segments,
    };

    let sec = SecurityContext::unrestricted();
    let old_docs = vocabulary_docs(700, 0x01);
    let new_docs = vocabulary_docs(9_000, 0x02);
    let old_section = write_section(
        StoredFieldsConfig::default().with_compression(StoredCompressionCodec::Lz4),
        &old_docs,
    );
    let new_section = write_section(StoredFieldsConfig::lz4_dict(), &new_docs);
    assert_eq!(section_codec(&old_section), StoredCompressionCodec::Lz4);
    assert_eq!(section_codec(&new_section), StoredCompressionCodec::Lz4Dict);

    let old_reader = segment_reader_for_section(
        85,
        StoredCompressionCodec::Lz4,
        old_docs.len() as u32,
        old_section,
    );
    let new_reader = segment_reader_for_section(
        86,
        StoredCompressionCodec::Lz4Dict,
        new_docs.len() as u32,
        new_section,
    );
    let old_live = LiveDocs::new_all_live(sample_ulid(85), old_docs.len() as u32).expect("live");
    let mut new_live =
        LiveDocs::new_all_live(sample_ulid(86), new_docs.len() as u32).expect("live");
    new_live
        .delete_many((0..new_docs.len() as u32).filter(|d| d % 5 == 1))
        .expect("delete");
    let inputs = [
        MergeSegmentInput::new(old_reader, old_live).expect("old input"),
        MergeSegmentInput::new(new_reader, new_live).expect("new input"),
    ];
    let merged_bytes =
        match compact_segments(&inputs, sample_ulid(87), &CompactionOptions::default())
            .expect("compact")
        {
            CompactionResult::Merged { writer, .. } => writer.into_bytes().expect("bytes").0,
            CompactionResult::AllDeleted { .. } => panic!("unexpected AllDeleted"),
        };
    let merged = Arc::new(QsegReader::open_bytes(merged_bytes).expect("open merged"));
    let merged_section = merged
        .section_bytes(SectionKind::StoredFields)
        .expect("merged section");
    assert_eq!(
        section_codec(merged_section),
        StoredCompressionCodec::ZstdDict,
        "background merges write Zstd dictionary blocks for segments of this size, whatever \
         codec the inputs used"
    );

    let mut expected: Vec<&Vec<u8>> = old_docs.iter().collect();
    expected.extend(
        new_docs
            .iter()
            .enumerate()
            .filter(|(id, _)| id % 5 != 1)
            .map(|(_, doc)| doc),
    );
    let seg = QsegSegmentReader::from_qseg(merged, None, None).expect("merged reader");
    block_on(async {
        let ids: Vec<u32> = (0..expected.len() as u32).collect();
        let got = seg.fetch_stored_sources(&ids, &sec).await.expect("fetch");
        for (slot, doc) in expected.iter().enumerate() {
            assert_eq!(got[slot].as_deref(), Some(doc.as_slice()), "doc {slot}");
        }
    });
}

#[test]
fn stored_fields_unknown_codec_tag_still_fails_cleanly() {
    let docs = vocabulary_docs(10, 0x03);
    let mut section = write_section(StoredFieldsConfig::lz4_dict(), &docs);
    // Codec byte 5 does not exist; the header CRC is recomputed so only the codec is at fault.
    section[6] = 5;
    recompute_header_crc(&mut section);
    let err = StoredFieldsHeader::decode_slice(
        &section[..STORED_FIELDS_HEADER_LEN],
        section.len() as u64,
    )
    .and_then(|header| header.compression_codec());
    assert!(err.is_err());
}

#[test]
fn stored_fields_merge_adopts_the_dictionary_shared_by_many_small_sources() {
    use quorix_index::stored_fields::section_zstd_dictionary;
    use quorix_index::{
        CompactionOptions, CompactionResult, LiveDocs, MergeSegmentInput, QsegSegmentReader,
        SegmentReader, compact_segments,
    };

    let sec = SecurityContext::unrestricted();
    // Train one dictionary on a first writer, then write four equal segments with it, so no
    // single source holds half of the raw bytes but all of them share the dictionary.
    let training_docs = varied_docs(4_000, 0x51ed);
    let mut trainer = StoredFieldsWriter::new(StoredFieldsConfig::zstd_dict_merge()).expect("w");
    for doc in &training_docs {
        trainer.append_raw_utf8(doc).expect("append");
    }
    let trained = trainer.finish().expect("finish trainer");
    let dict = section_zstd_dictionary(&trained)
        .expect("trained dictionary")
        .to_vec();

    let mut inputs = Vec::new();
    let mut all_docs: Vec<Vec<u8>> = Vec::new();
    let mut live_ids: Vec<usize> = Vec::new();
    for seed in 0..4u8 {
        let ulid = sample_ulid(80 + seed);
        let docs = varied_docs(1_500, 0xabc0 + u64::from(seed));
        let mut sf = StoredFieldsWriter::new(StoredFieldsConfig::zstd_dict_merge()).expect("w");
        sf.adopt_zstd_dictionary(&dict).expect("adopt");
        for doc in &docs {
            sf.append_raw_utf8(doc).expect("append");
        }
        let mut qseg = QsegWriter::new(ulid, docs.len() as u32)
            .expect("qseg")
            .with_codec_flags(StoredCompressionCodec::ZstdDict.qseg_codec_flag());
        sf.finish_into_qseg(&mut qseg).expect("finish sf");
        let (bytes, _) = qseg.into_bytes().expect("encode");
        let reader = Arc::new(QsegReader::open_bytes(bytes).expect("reader"));
        let mut live = LiveDocs::new_all_live(ulid, docs.len() as u32).expect("live");
        let deleted: Vec<u32> = if seed == 1 {
            (0..docs.len() as u32).filter(|d| d % 11 == 0).collect()
        } else {
            Vec::new()
        };
        live.delete_many(deleted.iter().copied()).expect("delete");
        for (idx, doc) in docs.iter().enumerate() {
            if !deleted.contains(&(idx as u32)) {
                live_ids.push(all_docs.len());
            }
            all_docs.push(doc.clone());
        }
        inputs.push(MergeSegmentInput::new(reader, live).expect("input"));
    }

    let merged_bytes =
        match compact_segments(&inputs, sample_ulid(90), &CompactionOptions::default())
            .expect("compact")
        {
            CompactionResult::Merged { writer, .. } => writer.into_bytes().expect("encode").0,
            CompactionResult::AllDeleted { .. } => panic!("unexpected AllDeleted"),
        };
    let merged = Arc::new(QsegReader::open_bytes(merged_bytes).expect("open"));
    let merged_section = merged
        .section_bytes(SectionKind::StoredFields)
        .expect("section");
    assert_eq!(
        section_zstd_dictionary(merged_section),
        Some(dict.as_slice())
    );

    let seg = QsegSegmentReader::from_qseg(merged, None, None).expect("seg");
    block_on(async {
        let probe: Vec<u32> = (0..live_ids.len() as u32).collect();
        let got = seg.fetch_stored_sources(&probe, &sec).await.expect("fetch");
        for (new_id, old_id) in live_ids.iter().enumerate() {
            assert_eq!(got[new_id].as_deref(), Some(all_docs[*old_id].as_slice()));
        }
    });
}

#[test]
fn force_merge_copies_shared_dict_blocks_verbatim_and_coalesces_undersized_blocks() {
    use quorix_index::stored_fields::{
        BLOCK_INDEX_ENTRY_LEN, BlockIndexEntry, section_zstd_dictionary,
    };
    use quorix_index::{
        CompactionOptions, CompactionResult, LiveDocs, MergeSegmentInput, QsegSegmentReader,
        SegmentReader, compact_segments,
    };

    let sec = SecurityContext::unrestricted();
    let cfg = StoredFieldsConfig::zstd_dict_flush();
    let training_docs = varied_docs(4_000, 0x9191);
    let mut trainer = StoredFieldsWriter::new(cfg).expect("w");
    for doc in &training_docs {
        trainer.append_raw_utf8(doc).expect("append");
    }
    let trained = trainer.finish().expect("finish trainer");
    let dict = section_zstd_dictionary(&trained)
        .expect("trained dictionary")
        .to_vec();

    // Build 4 segments sharing `dict`: segment 0 and 2 have full blocks (all live), segment 1
    // has deletes inside one block, and segment 3 is an undersized tail (< target_block_bytes/2).
    let mut inputs = Vec::new();
    let mut expected_docs: Vec<Vec<u8>> = Vec::new();
    let mut full_live_hashes: Vec<(u64, Vec<u8>)> = Vec::new();
    let undersized_limit = cfg.target_block_bytes / 2;
    let doc_counts = [1_600u32, 1_600u32, 1_600u32, 40u32];

    for (idx, &n_docs) in doc_counts.iter().enumerate() {
        let ulid = sample_ulid(110 + idx as u8);
        let docs = varied_docs(n_docs, 0xd000 + idx as u64);
        let mut sf = StoredFieldsWriter::new(cfg).expect("w");
        sf.adopt_zstd_dictionary(&dict).expect("adopt");
        for doc in &docs {
            sf.append_raw_utf8(doc).expect("append");
        }
        let mut qseg = QsegWriter::new(ulid, docs.len() as u32)
            .expect("qseg")
            .with_codec_flags(StoredCompressionCodec::ZstdDict.qseg_codec_flag());
        sf.finish_into_qseg(&mut qseg).expect("finish sf");
        let (bytes, _) = qseg.into_bytes().expect("encode");
        let reader = Arc::new(QsegReader::open_bytes(bytes).expect("reader"));

        let mut live = LiveDocs::new_all_live(ulid, docs.len() as u32).expect("live");
        let deleted: Vec<u32> = if idx == 1 {
            (0..docs.len() as u32).filter(|d| d % 17 == 0).collect()
        } else {
            Vec::new()
        };
        live.delete_many(deleted.iter().copied()).expect("delete");

        if idx == 0 || idx == 2 {
            let sec_bytes = reader
                .section_bytes(SectionKind::StoredFields)
                .expect("src section");
            let hdr = StoredFieldsHeader::decode_slice(
                &sec_bytes[..STORED_FIELDS_HEADER_LEN],
                sec_bytes.len() as u64,
            )
            .expect("src hdr");
            for bi in 0..hdr.block_count as usize {
                let off = hdr.block_index_offset as usize + bi * BLOCK_INDEX_ENTRY_LEN;
                let entry = BlockIndexEntry::decode(
                    sec_bytes[off..off + BLOCK_INDEX_ENTRY_LEN]
                        .try_into()
                        .expect("entry"),
                );
                if entry.uncompressed_len as usize >= undersized_limit {
                    let s = entry.block_offset as usize;
                    let e = s + entry.compressed_len as usize;
                    full_live_hashes.push((entry.block_xxh3_64, sec_bytes[s..e].to_vec()));
                }
            }
        }

        for (d_idx, doc) in docs.iter().enumerate() {
            if !deleted.contains(&(d_idx as u32)) {
                expected_docs.push(doc.clone());
            }
        }
        inputs.push(MergeSegmentInput::new(reader, live).expect("input"));
    }
    assert!(
        !full_live_hashes.is_empty(),
        "expected full all-live blocks to copy"
    );

    let merged_bytes = match compact_segments(
        &inputs,
        sample_ulid(120),
        &CompactionOptions::for_force_merge(),
    )
    .expect("compact")
    {
        CompactionResult::Merged { writer, .. } => writer.into_bytes().expect("encode").0,
        CompactionResult::AllDeleted { .. } => panic!("unexpected AllDeleted"),
    };
    let merged = Arc::new(QsegReader::open_bytes(merged_bytes).expect("open"));
    let merged_section = merged
        .section_bytes(SectionKind::StoredFields)
        .expect("section");
    assert_eq!(
        section_zstd_dictionary(merged_section),
        Some(dict.as_slice()),
        "force merge must reuse the shared level-1 dictionary"
    );

    let hdr = StoredFieldsHeader::decode_slice(
        &merged_section[..STORED_FIELDS_HEADER_LEN],
        merged_section.len() as u64,
    )
    .expect("hdr");
    let mut merged_blocks: std::collections::HashMap<u64, &[u8]> = std::collections::HashMap::new();
    let mut copied_hashes = std::collections::HashSet::new();
    for (hash, _) in &full_live_hashes {
        copied_hashes.insert(*hash);
    }
    let mut entry_hashes = Vec::new();
    for bi in 0..hdr.block_count as usize {
        let off = hdr.block_index_offset as usize + bi * BLOCK_INDEX_ENTRY_LEN;
        let entry = BlockIndexEntry::decode(
            merged_section[off..off + BLOCK_INDEX_ENTRY_LEN]
                .try_into()
                .expect("entry"),
        );
        let s = entry.block_offset as usize;
        let e = s + entry.compressed_len as usize;
        merged_blocks.insert(entry.block_xxh3_64, &merged_section[s..e]);
        entry_hashes.push((entry.block_xxh3_64, entry.uncompressed_len));
    }
    // An undersized block is only expected right before a verbatim-copied block (which flushes
    // pending decoded docs to keep document order) or as the very last block.
    for (bi, &(_, uncomp_len)) in entry_hashes.iter().enumerate() {
        let next_is_copied = entry_hashes
            .get(bi + 1)
            .is_some_and(|(h, _)| copied_hashes.contains(h));
        if bi + 1 < entry_hashes.len() && !next_is_copied {
            assert!(
                uncomp_len as usize >= undersized_limit,
                "interior block {bi} is undersized: {uncomp_len} bytes"
            );
        }
    }
    for (hash, orig_bytes) in &full_live_hashes {
        assert_eq!(
            merged_blocks.get(hash).copied(),
            Some(orig_bytes.as_slice()),
            "full all-live block {hash:#018x} was not copied verbatim"
        );
    }

    let seg = QsegSegmentReader::from_qseg(merged, None, None).expect("seg");
    block_on(async {
        let probe: Vec<u32> = (0..expected_docs.len() as u32).collect();
        let got = seg.fetch_stored_sources(&probe, &sec).await.expect("fetch");
        for (doc_id, expected) in expected_docs.iter().enumerate() {
            assert_eq!(got[doc_id].as_deref(), Some(expected.as_slice()));
        }
    });
}

#[test]
fn force_merge_handles_mixed_dicts_and_levels_and_second_force_merge_copies_live_blocks() {
    use quorix_index::stored_fields::{
        BLOCK_INDEX_ENTRY_LEN, BlockIndexEntry, section_zstd_dictionary,
    };
    use quorix_index::{
        CompactionOptions, CompactionResult, LiveDocs, MergeSegmentInput, QsegSegmentReader,
        SegmentReader, compact_segments,
    };

    let sec = SecurityContext::unrestricted();
    let cfg_l1 = StoredFieldsConfig::zstd_dict_flush(); // level 1
    let cfg_l3 = StoredFieldsConfig::zstd_dict_flush().with_zstd_level(3); // 1.1.x force-merge level 3

    // Train two distinct dictionaries (simulating a 1.1.x level-3 segment alongside a level-1 segment).
    let train_a = varied_docs(4_000, 0x3131);
    let mut tr_a = StoredFieldsWriter::new(cfg_l1).expect("tr a");
    for doc in &train_a {
        tr_a.append_raw_utf8(doc).expect("append");
    }
    let dict_a = section_zstd_dictionary(&tr_a.finish().expect("finish a"))
        .expect("dict a")
        .to_vec();

    let train_b = varied_docs(4_000, 0x7272);
    let mut tr_b = StoredFieldsWriter::new(cfg_l3).expect("tr b");
    for doc in &train_b {
        tr_b.append_raw_utf8(doc).expect("append");
    }
    let dict_b = section_zstd_dictionary(&tr_b.finish().expect("finish b"))
        .expect("dict b")
        .to_vec();
    assert_ne!(dict_a, dict_b);

    let docs_0 = varied_docs(1_800, 0xaa01);
    let docs_1 = varied_docs(1_800, 0xbb02);
    let docs_2 = varied_docs(1_400, 0xcc03);

    let build_seg = |ulid_seed: u8, cfg: StoredFieldsConfig, dict: &[u8], docs: &[Vec<u8>]| {
        let ulid = sample_ulid(ulid_seed);
        let mut sf = StoredFieldsWriter::new(cfg).expect("sf");
        sf.adopt_zstd_dictionary(dict).expect("adopt");
        for doc in docs {
            sf.append_raw_utf8(doc).expect("append");
        }
        let mut qseg = QsegWriter::new(ulid, docs.len() as u32)
            .expect("qseg")
            .with_codec_flags(StoredCompressionCodec::ZstdDict.qseg_codec_flag());
        sf.finish_into_qseg(&mut qseg).expect("finish sf");
        let (bytes, _) = qseg.into_bytes().expect("encode");
        Arc::new(QsegReader::open_bytes(bytes).expect("open"))
    };

    // Mix level-1 (dict A) and level-3 (dict B) segments (simulating 1.1.x + 1.2.x).
    let seg_0 = build_seg(130, cfg_l1, &dict_a, &docs_0);
    let seg_1 = build_seg(131, cfg_l1, &dict_a, &docs_1);
    let seg_2 = build_seg(132, cfg_l3, &dict_b, &docs_2);

    let inputs = vec![
        MergeSegmentInput::new(
            Arc::clone(&seg_0),
            LiveDocs::new_all_live(sample_ulid(130), docs_0.len() as u32).expect("l0"),
        )
        .expect("i0"),
        MergeSegmentInput::new(
            Arc::clone(&seg_1),
            LiveDocs::new_all_live(sample_ulid(131), docs_1.len() as u32).expect("l1"),
        )
        .expect("i1"),
        MergeSegmentInput::new(
            Arc::clone(&seg_2),
            LiveDocs::new_all_live(sample_ulid(132), docs_2.len() as u32).expect("l2"),
        )
        .expect("i2"),
    ];

    let mut expected_1: Vec<Vec<u8>> = Vec::new();
    expected_1.extend_from_slice(&docs_0);
    expected_1.extend_from_slice(&docs_1);
    expected_1.extend_from_slice(&docs_2);

    let merged_1_bytes = match compact_segments(
        &inputs,
        sample_ulid(135),
        &CompactionOptions::for_force_merge(),
    )
    .expect("first force merge")
    {
        CompactionResult::Merged { writer, .. } => writer.into_bytes().expect("encode").0,
        CompactionResult::AllDeleted { .. } => panic!("unexpected AllDeleted"),
    };
    let merged_1 = Arc::new(QsegReader::open_bytes(merged_1_bytes).expect("open m1"));
    let sec_1 = merged_1
        .section_bytes(SectionKind::StoredFields)
        .expect("sec 1");
    let m1_dict = section_zstd_dictionary(sec_1).expect("m1 dict").to_vec();
    assert_eq!(m1_dict, dict_a, "dominant level-1 dict must be reused");

    let seg_r1 = QsegSegmentReader::from_qseg(Arc::clone(&merged_1), None, None).expect("r1");
    block_on(async {
        let probe: Vec<u32> = (0..expected_1.len() as u32).collect();
        let got = seg_r1
            .fetch_stored_sources(&probe, &sec)
            .await
            .expect("fetch m1");
        for (doc_id, exp) in expected_1.iter().enumerate() {
            assert_eq!(got[doc_id].as_deref(), Some(exp.as_slice()));
        }
    });

    // Second forced merge of the already-merged segment with deletes only in its first block.
    let hdr_1 =
        StoredFieldsHeader::decode_slice(&sec_1[..STORED_FIELDS_HEADER_LEN], sec_1.len() as u64)
            .expect("hdr 1");
    assert!(
        hdr_1.block_count >= 4,
        "need multiple blocks for partial delete test"
    );
    let undersized_limit = cfg_l1.target_block_bytes / 2;

    let mut untouched_blocks: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut m1_undersized = 0usize;
    let mut first_block_docs = 0u32;
    for bi in 0..hdr_1.block_count as usize {
        let off = hdr_1.block_index_offset as usize + bi * BLOCK_INDEX_ENTRY_LEN;
        let entry = BlockIndexEntry::decode(
            sec_1[off..off + BLOCK_INDEX_ENTRY_LEN]
                .try_into()
                .expect("entry"),
        );
        if (entry.uncompressed_len as usize) < undersized_limit {
            m1_undersized += 1;
        }
        if bi == 0 {
            first_block_docs = entry.doc_count;
        } else if entry.uncompressed_len as usize >= undersized_limit {
            let s = entry.block_offset as usize;
            let e = s + entry.compressed_len as usize;
            untouched_blocks.push((entry.block_xxh3_64, sec_1[s..e].to_vec()));
        }
    }
    assert!(!untouched_blocks.is_empty());

    // Delete 3 docs inside block 0 only; all other full blocks remain all-live and untouched.
    let deleted: Vec<u32> = vec![0, first_block_docs / 2, first_block_docs - 1];
    let mut live_2 = LiveDocs::new_all_live(sample_ulid(135), expected_1.len() as u32).expect("l2");
    live_2.delete_many(deleted.iter().copied()).expect("delete");
    let expected_2: Vec<Vec<u8>> = expected_1
        .into_iter()
        .enumerate()
        .filter_map(|(d, v)| (!deleted.contains(&(d as u32))).then_some(v))
        .collect();

    let merged_2_bytes = match compact_segments(
        &[MergeSegmentInput::new(merged_1, live_2).expect("i m1")],
        sample_ulid(136),
        &CompactionOptions::for_force_merge(),
    )
    .expect("second force merge")
    {
        CompactionResult::Merged { writer, .. } => writer.into_bytes().expect("encode").0,
        CompactionResult::AllDeleted { .. } => panic!("unexpected AllDeleted"),
    };
    let merged_2 = Arc::new(QsegReader::open_bytes(merged_2_bytes).expect("open m2"));
    let sec_2 = merged_2
        .section_bytes(SectionKind::StoredFields)
        .expect("sec 2");
    assert_eq!(section_zstd_dictionary(sec_2), Some(m1_dict.as_slice()));

    let hdr_2 =
        StoredFieldsHeader::decode_slice(&sec_2[..STORED_FIELDS_HEADER_LEN], sec_2.len() as u64)
            .expect("hdr 2");
    let mut m2_blocks = std::collections::HashMap::new();
    let mut undersized_count = 0usize;
    for bi in 0..hdr_2.block_count as usize {
        let off = hdr_2.block_index_offset as usize + bi * BLOCK_INDEX_ENTRY_LEN;
        let entry = BlockIndexEntry::decode(
            sec_2[off..off + BLOCK_INDEX_ENTRY_LEN]
                .try_into()
                .expect("entry"),
        );
        if (entry.uncompressed_len as usize) < undersized_limit {
            undersized_count += 1;
        }
        let s = entry.block_offset as usize;
        let e = s + entry.compressed_len as usize;
        m2_blocks.insert(entry.block_xxh3_64, &sec_2[s..e]);
    }
    // Every untouched full live block must be copied verbatim without recompression.
    for (hash, orig) in &untouched_blocks {
        assert_eq!(
            m2_blocks.get(hash).copied(),
            Some(orig.as_slice()),
            "second force merge recompressed untouched block {hash:#018x}"
        );
    }
    // Verify the second forced merge does not create new undersized blocks beyond what
    // `merged_1` already carried.
    assert!(
        undersized_count <= m1_undersized,
        "second force merge increased undersized blocks: {m1_undersized} -> {undersized_count}"
    );

    let seg_r2 = QsegSegmentReader::from_qseg(merged_2, None, None).expect("r2");
    block_on(async {
        let probe: Vec<u32> = (0..expected_2.len() as u32).collect();
        let got = seg_r2
            .fetch_stored_sources(&probe, &sec)
            .await
            .expect("fetch m2");
        for (doc_id, exp) in expected_2.iter().enumerate() {
            assert_eq!(got[doc_id].as_deref(), Some(exp.as_slice()));
        }
    });
}
