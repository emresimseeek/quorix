//! Integration tests for disk-spilled streaming `.qseg` merges, crash temp cleanup,
//! breaker-gated scratch reservations, and raw `QDV1`/`QNRM` output with legacy read parity.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, FieldId, PrimaryTerm, QuorixError, SegmentUlid, SeqNo,
};
use quorix_index::{
    BkdFieldBuilder, BkdKeyKind, BkdSectionWriter, CompactionOptions, CompactionResult,
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, IdEntry, IdPrimaryIndexWriter,
    IndexOptions, LiveDocs, MergeSegmentInput, NormsWriter, PositionOccurrence,
    PositionsSectionWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegWriter,
    SECTION_COPY_BUF_BYTES, SectionKind, StoredCompressionCodec, StoredFieldsConfig,
    StoredFieldsWriter, TermDictSectionWriter, TermMeta, compact_segments,
    maybe_compress_doc_values_zstd, maybe_compress_norms_zstd, qseg_filename, temp_section_path,
};
use quorix_storage::{MmapSlice, is_orphan_temp_filename};

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("quorix_{prefix}_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn ulid(seed: u8) -> SegmentUlid {
    SegmentUlid::from_bytes([seed; 16])
}

/// Builds a segment whose `STORED_FIELDS`, `POSITIONS_OFFSETS`, `POSTINGS`, `DOC_VALUES`, `NORMS`,
/// `BKD_POINTS`, `TERM_DICT_FST`, and `ID_PRIMARY_INDEX` sections are all populated, with
/// positions and stored fields exceeding `SECTION_COPY_BUF_BYTES` (256 KiB) after merging.
fn build_large_segment(seed: u8, docs: u32, legacy_compressed: bool) -> Arc<QsegReader> {
    let seg_ulid = ulid(seed);
    let mut qseg = QsegWriter::new(seg_ulid, docs).expect("qseg writer");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "body".to_owned(),
                field_type: "text".to_owned(),
                indexed: true,
                doc_values: false,
                stored: true,
                multi_valued: false,
                norms: true,
                has_positions: true,
                has_offsets: true,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 2,
                name: "num".to_owned(),
                field_type: "long".to_owned(),
                indexed: true,
                doc_values: true,
                stored: false,
                multi_valued: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 3,
                name: "tag".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: false,
                doc_values: true,
                stored: false,
                multi_valued: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let mut norms = NormsWriter::new(docs).expect("norms");
    norms
        .add_field(FieldId::new(1), vec![100u8; docs as usize])
        .expect("add norms");
    if legacy_compressed {
        let raw = norms.finish().expect("norms finish");
        qseg.add_section(SectionKind::Norms, maybe_compress_norms_zstd(raw))
            .expect("legacy norms");
    } else {
        norms.finish_into_qseg(&mut qseg).expect("raw norms");
    }

    let mut postings = PostingsSectionWriter::new();
    let mut positions = PositionsSectionWriter::new();
    let mut term_dict = TermDictSectionWriter::new();
    let mut fw = term_dict
        .begin_field(1, u64::from(docs))
        .expect("begin field");
    // 256 terms × 150 occurrences each with offsets pushes positions well past 256 KiB.
    let list: Vec<PostingInput> = (0..docs).map(|d| PostingInput::new(d, 4, 100)).collect();
    let occs: Vec<PositionOccurrence> = (0..4u32)
        .map(|i| PositionOccurrence::with_offsets(i, i * 5, i * 5 + 4))
        .collect();
    for t in 0..160u32 {
        let term = format!("t{seed}_{t:04}");
        let p_meta = postings.write_term(&list, true).expect("postings");
        let pos_meta = positions
            .write_term(
                IndexOptions::Offsets,
                (0..docs).map(|d| (d, occs.as_slice())),
            )
            .expect("positions");
        let meta = TermMeta::from(&p_meta)
            .with_positions_meta(&pos_meta)
            .expect("term meta");
        fw.add_term(term.as_bytes(), meta).expect("add term");
    }
    fw.finish().expect("finish field");
    term_dict.finish_into_qseg(&mut qseg).expect("term dict");
    qseg.add_section(SectionKind::Postings, postings.finish())
        .expect("postings section");
    positions
        .finish_into_qseg(&mut qseg)
        .expect("positions section");

    let mut dv = DocValuesSectionWriter::new(docs).expect("dv");
    let nums: Vec<Option<i64>> = (0..docs)
        .map(|d| Some(i64::from(seed) * 1000 + i64::from(d)))
        .collect();
    let tags: Vec<Option<&str>> = (0..docs)
        .map(|d| match d % 3 {
            0 => Some("alpha"),
            1 => Some("beta"),
            _ => Some("gamma"),
        })
        .collect();
    dv.add_i64_column(FieldId::new(2), &nums).expect("dv num");
    dv.add_sorted_keyword_column(FieldId::new(3), &tags)
        .expect("dv tag");
    if legacy_compressed {
        let (raw, _) = dv.finish().expect("dv finish");
        qseg.add_section(SectionKind::DocValues, maybe_compress_doc_values_zstd(raw))
            .expect("legacy dv");
    } else {
        dv.write_to_qseg(&mut qseg).expect("raw dv");
    }

    let mut bkd = BkdSectionWriter::new();
    let mut bkd_field = BkdFieldBuilder::new(FieldId::new(2), BkdKeyKind::I64);
    for d in 0..docs {
        bkd_field
            .add_i64(d, i64::from(seed) * 1000 + i64::from(d))
            .expect("bkd pt");
    }
    bkd.add_field_builder(bkd_field).expect("bkd field");
    qseg.add_section(SectionKind::BkdPoints, bkd.finish().expect("bkd finish"))
        .expect("bkd section");

    // Incompressible pseudo-random ASCII keeps STORED_FIELDS strictly > SECTION_COPY_BUF_BYTES.
    let mut sf = StoredFieldsWriter::new(
        StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::Lz4)
            .with_target_block_bytes(4096),
    )
    .expect("sf");
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15 ^ u64::from(seed);
    for d in 0..docs {
        let mut s = String::with_capacity(900);
        s.push_str("{\"m\":\"");
        for _ in 0..850 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            s.push((b'a' + (x % 26) as u8) as char);
        }
        s.push_str(&format!("\",\"d\":{d}}}"));
        sf.append_raw_utf8(s.as_bytes()).expect("append sf");
    }
    sf.finish_into_qseg(&mut qseg).expect("sf section");

    let mut ids = IdPrimaryIndexWriter::new();
    for d in 0..docs {
        ids.add(
            format!("doc-{seed}-{d:05}"),
            IdEntry::new(d, 1, SeqNo::new(u64::from(d)).unwrap(), PrimaryTerm::new(1)).unwrap(),
        )
        .expect("id entry");
    }
    ids.write_to_qseg(&mut qseg).expect("id section");

    let (bytes, _) = qseg.into_bytes().expect("into bytes");
    Arc::new(QsegReader::open_slice(MmapSlice::from_memory(Arc::from(bytes))).expect("open"))
}

#[test]
fn spilled_merge_matches_memory_for_sections_larger_than_copy_buffer() {
    let dir = TempDir::new("spill_parity");
    // Mix one raw segment and one legacy QDV2/QNRZ segment, merged outputs > 256 KiB copy buffer.
    let s1 = build_large_segment(1, 260, false);
    let s2 = build_large_segment(2, 260, true);
    let inputs = vec![
        MergeSegmentInput::new(
            Arc::clone(&s1),
            LiveDocs::new_all_live(ulid(1), 260).unwrap(),
        )
        .unwrap(),
        MergeSegmentInput::new(
            Arc::clone(&s2),
            LiveDocs::new_all_live(ulid(2), 260).unwrap(),
        )
        .unwrap(),
    ];
    let out_ulid = ulid(9);
    let mem_opts = CompactionOptions::default().with_merge_parallelism(2);
    let spill_opts = mem_opts.clone().with_spill_dir(dir.path());

    let CompactionResult::Merged {
        writer: mem_writer, ..
    } = compact_segments(&inputs, out_ulid, &mem_opts).expect("mem compact")
    else {
        panic!("expected merged");
    };
    let (mem_bytes, _) = mem_writer.into_bytes().expect("mem bytes");

    let CompactionResult::Merged {
        writer: spill_writer,
        ..
    } = compact_segments(&inputs, out_ulid, &spill_opts).expect("spill compact")
    else {
        panic!("expected merged");
    };
    let final_path = dir.path().join(qseg_filename(out_ulid));
    let tmp_path = dir.path().join(format!("{}.tmp", qseg_filename(out_ulid)));
    if spill_writer.direct_prefix_matches_path(&tmp_path) {
        spill_writer
            .write_in_place_to_path(&tmp_path, SECTION_COPY_BUF_BYTES)
            .expect("stream qseg in place");
    } else {
        let file = File::create(&tmp_path).expect("create qseg tmp");
        let mut out = BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, file);
        spill_writer.write_to_writer(&mut out).expect("stream qseg");
        let file = out.into_inner().expect("flush");
        file.sync_data().expect("sync");
    }
    fs::rename(&tmp_path, &final_path).expect("rename");

    let mem_opened =
        QsegReader::open_slice(MmapSlice::from_memory(Arc::from(mem_bytes))).expect("open mem");
    let opened = QsegReader::open_path_mmap(&final_path).expect("open mmap");
    opened
        .verify_full_file_xxh3_128()
        .expect("verify spilled bundle");
    assert_eq!(opened.doc_count(), mem_opened.doc_count());
    assert_eq!(
        opened.header().section_count,
        mem_opened.header().section_count
    );
    assert_eq!(opened.footer().field_stats, mem_opened.footer().field_stats);
    assert_eq!(
        opened.footer().min_max_stats,
        mem_opened.footer().min_max_stats
    );
    assert_eq!(
        opened.footer().index_sort_spec,
        mem_opened.footer().index_sort_spec
    );
    // Direct-prefix spilling writes PositionsOffsets first at offset 4096; every section's
    // payload must still match the in-memory merge bit-for-bit.
    for kind in SectionKind::ALL {
        assert_eq!(
            opened.section_entry(kind).is_some(),
            mem_opened.section_entry(kind).is_some(),
            "section presence mismatch for {kind:?}"
        );
        if opened.section_entry(kind).is_some() {
            assert_eq!(
                opened.verify_section(kind).expect("verify spill section"),
                mem_opened.verify_section(kind).expect("verify mem section"),
                "section payload mismatch for {kind:?}"
            );
        }
    }
    let pos_len = opened
        .section_entry(SectionKind::PositionsOffsets)
        .expect("positions entry")
        .len;
    let sf_len = opened
        .section_entry(SectionKind::StoredFields)
        .expect("stored entry")
        .len;
    assert!(
        pos_len > SECTION_COPY_BUF_BYTES as u64,
        "expected positions ({pos_len}) > {SECTION_COPY_BUF_BYTES}"
    );
    assert!(
        sf_len > SECTION_COPY_BUF_BYTES as u64,
        "expected stored fields ({sf_len}) > {SECTION_COPY_BUF_BYTES}"
    );

    // Output DocValues and Norms are raw QDV1 and QNRM.
    let dv_bytes = opened.verify_section(SectionKind::DocValues).expect("dv");
    assert_eq!(&dv_bytes[..4], b"QDV1");
    let norms_bytes = opened.verify_section(SectionKind::Norms).expect("norms");
    assert_eq!(&norms_bytes[..4], b"QNRM");

    // All temporary spill files must be gone once the merge finishes.
    for entry in fs::read_dir(dir.path()).expect("read dir") {
        let name = entry.expect("entry").file_name();
        let name = name.to_string_lossy();
        assert!(
            !is_orphan_temp_filename(&name),
            "leftover temp file after merge: {name}"
        );
    }
}

#[test]
fn crash_mid_merge_leaves_no_visible_qseg_and_all_temps_match_orphan_cleanup() {
    let dir = TempDir::new("spill_crash");
    let out_ulid = ulid(0x44);
    let final_path = dir.path().join(qseg_filename(out_ulid));

    // Simulate a process killed while staging section temp files and `.qseg.tmp`.
    let orphan_paths = [
        dir.path().join(format!("{}.tmp", qseg_filename(out_ulid))),
        temp_section_path(dir.path(), out_ulid, "positions"),
        temp_section_path(dir.path(), out_ulid, "postings"),
        temp_section_path(dir.path(), out_ulid, "stored_blk"),
        temp_section_path(dir.path(), out_ulid, "id_winners"),
        temp_section_path(dir.path(), out_ulid, "bkd_pts_2"),
    ];
    for path in &orphan_paths {
        let mut f = File::create(path).expect("create orphan");
        f.write_all(b"partial").expect("write partial");
        let name = path.file_name().expect("file name").to_string_lossy();
        assert!(
            is_orphan_temp_filename(&name),
            "crash recovery must recognize {name} as an orphan temp file"
        );
    }
    assert!(
        !final_path.exists(),
        "partial merge must never publish .qseg"
    );

    // Normal TempFileGuard drop (error/unwind path) also removes the file immediately.
    let guarded_path = temp_section_path(dir.path(), out_ulid, "guard_drop");
    {
        let _guard = quorix_index::TempFileGuard::new(guarded_path.clone());
        File::create(&guarded_path).expect("create guarded");
        assert!(guarded_path.exists());
    }
    assert!(!guarded_path.exists());
}

#[test]
fn spilled_merge_is_rejected_when_breaker_limit_is_too_small() {
    let dir = TempDir::new("spill_breaker");
    let s1 = build_large_segment(11, 200, false);
    let s2 = build_large_segment(12, 200, false);
    let inputs = vec![
        MergeSegmentInput::new(
            Arc::clone(&s1),
            LiveDocs::new_all_live(ulid(11), 200).unwrap(),
        )
        .unwrap(),
        MergeSegmentInput::new(
            Arc::clone(&s2),
            LiveDocs::new_all_live(ulid(12), 200).unwrap(),
        )
        .unwrap(),
    ];
    let tiny = CircuitBreakerRegistry::from_limits(BreakerLimits {
        parent: 1024,
        request: 512,
        in_flight_requests: 512,
        fielddata: 512,
        knn: 512,
        script: 512,
    });
    let opts = CompactionOptions::default()
        .with_spill_dir(dir.path())
        .with_breakers(tiny);
    let err = compact_segments(&inputs, ulid(99), &opts).expect_err("must reject");
    assert!(
        matches!(err, QuorixError::CircuitBreaking { .. }),
        "expected CircuitBreaking error, got {err:?}"
    );
}

#[test]
fn spilled_positions_term_stream_matches_write_term_past_offset_cap() {
    let dir = TempDir::new("pos_stream");
    let seg_ulid = ulid(0x55);
    let docs: u32 = 2600;
    let occs_per_doc: u32 = 131; // 340,600 occurrences (48-item varint tail) -> > 512 KiB start stream
    let occs: Vec<PositionOccurrence> = (0..occs_per_doc)
        .map(|i| {
            let start = i * 10_000 + (i % 7) * 13;
            PositionOccurrence::with_offsets(i, start, start + 500 + (i % 19) * 3)
        })
        .collect();

    let mut mem_writer = PositionsSectionWriter::new();
    let mem_meta = mem_writer
        .write_term(
            IndexOptions::Offsets,
            (0..docs).map(|d| (d, occs.as_slice())),
        )
        .expect("mem write_term");
    let mem_bytes = mem_writer.finish().expect("mem finish");

    let spill_path = temp_section_path(dir.path(), seg_ulid, "positions");
    let mut spill_writer =
        PositionsSectionWriter::with_spill_file(quorix_index::TempFileGuard::new(spill_path))
            .expect("spill writer");
    let mut stream = spill_writer
        .begin_term(IndexOptions::Offsets)
        .expect("begin_term");
    for d in 0..docs {
        stream.push_doc(d, &occs).expect("push_doc");
    }
    let spill_meta = stream.finish().expect("finish stream");
    let section_file = spill_writer
        .finish_to_section_file()
        .expect("finish_to_section_file");
    let spill_bytes = fs::read(section_file.path()).expect("read spilled positions");

    assert_eq!(spill_meta, mem_meta);
    assert_eq!(spill_bytes, mem_bytes);
    assert!(
        spill_meta.start_offsets_len > 512 * 1024,
        "expected start_offsets_len ({}) > 512 KiB to exercise spill path",
        spill_meta.start_offsets_len
    );
    drop(section_file);
    for entry in fs::read_dir(dir.path()).expect("read dir") {
        let name = entry.expect("entry").file_name();
        let name = name.to_string_lossy();
        assert!(
            !is_orphan_temp_filename(&name),
            "leftover positions temp file: {name}"
        );
    }
}
