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

fn seg_norm(field_id: u32, seed: u8, doc: u32) -> u8 {
    match field_id {
        1 => (doc.wrapping_mul(37) ^ u32::from(seed)) as u8,
        _ => (doc.wrapping_mul(53) ^ (u32::from(seed) * 3)) as u8,
    }
}

fn seg_sort_key(seed: u8, docs: u32, doc: u32) -> i64 {
    (docs - doc) as i64 * 10 + i64::from(seed)
}

/// Builds a synthetic segment with deterministic pseudo-random postings, positions, offsets,
/// norms, stored documents, and optional nested `BLOCK_JOIN_META` + sort doc-values.
#[allow(clippy::type_complexity)]
fn build_part_b_segment(
    seed: u8,
    docs: u32,
    nested: bool,
    term_specs: &[(&str, u32, Vec<(u32, Vec<PositionOccurrence>)>)],
) -> (Arc<QsegReader>, Vec<Vec<u8>>) {
    let seg_ulid = ulid(seed);
    let mut qseg = QsegWriter::new(seg_ulid, docs).expect("qseg writer");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "pos_only".to_owned(),
                field_type: "text".to_owned(),
                indexed: true,
                doc_values: false,
                stored: false,
                multi_valued: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 2,
                name: "with_offsets".to_owned(),
                field_type: "text".to_owned(),
                indexed: true,
                doc_values: false,
                stored: false,
                multi_valued: false,
                norms: true,
                has_positions: true,
                has_offsets: true,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 3,
                name: "sort_key".to_owned(),
                field_type: "long".to_owned(),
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

    let norms_1: Vec<u8> = (0..docs).map(|d| seg_norm(1, seed, d)).collect();
    let norms_2: Vec<u8> = (0..docs).map(|d| seg_norm(2, seed, d)).collect();
    let mut norms = NormsWriter::new(docs).expect("norms");
    norms
        .add_field(FieldId::new(1), norms_1.clone())
        .expect("n1");
    norms
        .add_field(FieldId::new(2), norms_2.clone())
        .expect("n2");
    norms.finish_into_qseg(&mut qseg).expect("norms finish");

    let mut postings = PostingsSectionWriter::new();
    let mut positions = PositionsSectionWriter::new();
    let mut term_dict = TermDictSectionWriter::new();

    for &(field_id, opts, field_norms) in &[
        (1u32, IndexOptions::Positions, &norms_1),
        (2u32, IndexOptions::Offsets, &norms_2),
    ] {
        let mut fw = term_dict
            .begin_field(field_id, docs as u64)
            .expect("begin field");
        let mut matching: Vec<_> = term_specs
            .iter()
            .filter(|(_, fid, _)| *fid == field_id)
            .collect();
        matching.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        for (term, _, entries) in matching {
            if entries.is_empty() {
                continue;
            }
            let pis: Vec<PostingInput> = entries
                .iter()
                .map(|(doc, occs)| {
                    PostingInput::new(*doc, occs.len() as u32, field_norms[*doc as usize])
                })
                .collect();
            let pmeta = postings
                .write_term_auto(&pis, true, docs, quorix_index::DenseBitsetConfig::default())
                .expect("write postings");
            let pos_meta = positions
                .write_term(
                    opts,
                    entries.iter().map(|(doc, occs)| (*doc, occs.as_slice())),
                )
                .expect("write positions");
            let meta = TermMeta::from(&pmeta)
                .with_positions_meta(&pos_meta)
                .expect("with pos meta");
            fw.add_term(term.as_bytes(), meta).expect("add term");
        }
        fw.finish().expect("finish field");
    }
    term_dict.finish_into_qseg(&mut qseg).expect("td finish");
    postings
        .finish_into_qseg(&mut qseg)
        .expect("postings finish");
    positions
        .finish_into_qseg(&mut qseg)
        .expect("positions finish");

    let mut dv = DocValuesSectionWriter::new(docs).expect("dv");
    let sort_vals: Vec<Option<i64>> = (0..docs)
        .map(|d| Some(seg_sort_key(seed, docs, d)))
        .collect();
    dv.add_i64_column(FieldId::new(3), &sort_vals)
        .expect("sort dv");
    dv.write_to_qseg(&mut qseg).expect("dv finish");

    let mut sf = StoredFieldsWriter::new(StoredFieldsConfig::default()).expect("sf");
    let mut stored_docs = Vec::with_capacity(docs as usize);
    for d in 0..docs {
        let json = format!(r#"{{"s":{seed},"d":{d},"v":"payload_{seed}_{d}"}}"#).into_bytes();
        sf.append_raw_utf8(&json).expect("append sf");
        stored_docs.push(json);
    }
    sf.finish_into_qseg(&mut qseg).expect("sf finish");

    if nested {
        let mut root_bits = quorix_common::FixedBitset::new_empty(docs);
        for d in (1..docs).step_by(2) {
            root_bits.set(d);
        }
        if docs > 0 {
            root_bits.set(docs - 1);
        }
        let bj = quorix_index::BlockJoinWriter::from_root_bitset(root_bits).expect("bj");
        bj.write_to_qseg(&mut qseg).expect("bj write");
    }

    let (bytes, _) = qseg.into_bytes().expect("qseg encode");
    (
        Arc::new(QsegReader::open_bytes(bytes).expect("open qseg")),
        stored_docs,
    )
}

fn gen_occs(seed: u64, count: usize, with_offsets: bool) -> Vec<PositionOccurrence> {
    let mut state = seed.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut pos = (next() % 5) as u32;
    let mut start = (next() % 10) as u32;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        pos += (next() % 4) as u32; // allows pos_inc == 0 repeats
        if with_offsets {
            start += (next() % 6) as u32;
            let len = 1 + (next() % 12) as u32;
            out.push(PositionOccurrence::with_offsets(pos, start, start + len));
        } else {
            out.push(PositionOccurrence::position_only(pos));
        }
    }
    out
}

type TermSpec = (&'static str, u32, Vec<(u32, Vec<PositionOccurrence>)>);
type PostingOracle = (u32, u32, Vec<PositionOccurrence>);
type BlockImpacts = Vec<(u32, Vec<quorix_index::Impact>)>;
type InvertedDumpRow = (
    u32,
    Vec<u8>,
    u32,
    u64,
    Vec<PostingOracle>,
    BlockImpacts, // L0 block-max frontiers
    BlockImpacts, // L1 superblock-max frontiers
);

struct SourceOracle {
    seed: u8,
    docs: u32,
    nested: bool,
    specs: Vec<TermSpec>,
    stored_docs: Vec<Vec<u8>>,
    live: LiveDocs,
}

/// Computes the expected merged inverted state (including L0/L1 block-max frontiers), stored
/// documents, and optional nested root doc IDs directly from the source documents — independent of
/// any merge code path.
fn build_expected_oracle(
    sources: &[SourceOracle],
    sorted: bool,
) -> (Vec<InvertedDumpRow>, Vec<Vec<u8>>, Option<Vec<u32>>) {
    use std::collections::BTreeMap;
    const POSTING_BLOCK_LEN: usize = 128;

    let mut live_entries: Vec<(usize, u32, i64)> = Vec::new();
    for (seg_idx, src) in sources.iter().enumerate() {
        for d in 0..src.docs {
            if src.live.is_live(d) {
                live_entries.push((seg_idx, d, seg_sort_key(src.seed, src.docs, d)));
            }
        }
    }
    if sorted {
        live_entries.sort_by_key(|&(seg_idx, d, key)| (key, seg_idx, d));
    }

    let mut remap: Vec<Vec<Option<u32>>> = sources
        .iter()
        .map(|s| vec![None; s.docs as usize])
        .collect();
    let mut expected_stored = Vec::with_capacity(live_entries.len());
    let mut expected_roots = Vec::new();
    let any_nested = sources.iter().any(|s| s.nested);

    for (new_doc_usize, &(seg_idx, old_doc, _)) in live_entries.iter().enumerate() {
        let new_doc = new_doc_usize as u32;
        remap[seg_idx][old_doc as usize] = Some(new_doc);
        expected_stored.push(sources[seg_idx].stored_docs[old_doc as usize].clone());
        if sources[seg_idx].nested && (old_doc % 2 == 1 || old_doc + 1 == sources[seg_idx].docs) {
            expected_roots.push(new_doc);
        }
    }

    // Group postings by (field_id, term_bytes).
    type RawPosting = (u32, u32, u8, Vec<PositionOccurrence>);
    let mut terms: BTreeMap<(u32, Vec<u8>), Vec<RawPosting>> = BTreeMap::new();
    for (seg_idx, src) in sources.iter().enumerate() {
        for (term, fid, entries) in &src.specs {
            for (old_doc, occs) in entries {
                let Some(new_doc) = remap[seg_idx][*old_doc as usize] else {
                    continue;
                };
                let norm = seg_norm(*fid, src.seed, *old_doc);
                terms
                    .entry((*fid, term.as_bytes().to_vec()))
                    .or_default()
                    .push((new_doc, occs.len() as u32, norm, occs.clone()));
            }
        }
    }

    let mut rows = Vec::with_capacity(terms.len());
    for ((fid, term_bytes), mut postings) in terms {
        postings.sort_unstable_by_key(|p| p.0);
        let doc_freq = postings.len() as u32;
        let total_term_freq: u64 = postings.iter().map(|p| u64::from(p.1)).sum();

        let mut l0_impacts = Vec::new();
        let mut l1_impacts = Vec::new();
        if doc_freq as usize >= POSTING_BLOCK_LEN {
            let mut l1_frontier = quorix_index::ImpactFrontier::new();
            let mut l1_count = 0usize;
            for (chunk_idx, chunk) in postings.chunks(POSTING_BLOCK_LEN).enumerate() {
                let mut l0_frontier = quorix_index::ImpactFrontier::new();
                for &(_, freq, norm, _) in chunk {
                    l0_frontier.push(freq, norm);
                }
                let last_doc = chunk.last().expect("non-empty chunk").0;
                l1_frontier.merge(&l0_frontier);
                l0_impacts.push((last_doc, l0_frontier.as_slice().to_vec()));
                l1_count += 1;
                if l1_count == quorix_index::L1_SUPERBLOCK_BLOCKS
                    || (chunk_idx + 1) * POSTING_BLOCK_LEN >= postings.len()
                {
                    l1_impacts.push((last_doc, l1_frontier.as_slice().to_vec()));
                    l1_frontier = quorix_index::ImpactFrontier::new();
                    l1_count = 0;
                }
            }
        }

        let decoded: Vec<PostingOracle> = postings
            .into_iter()
            .map(|(d, f, _, occs)| (d, f, occs))
            .collect();
        rows.push((
            fid,
            term_bytes,
            doc_freq,
            total_term_freq,
            decoded,
            l0_impacts,
            l1_impacts,
        ));
    }

    (rows, expected_stored, any_nested.then_some(expected_roots))
}

/// Reads the merged segment via `open_term_cursor` + `PositionsReader::next_occurrence` (never
/// `visit_term_postings`) so the oracle independently catches any posting or position loss.
fn dump_inverted_state(qseg: &QsegReader) -> Vec<(InvertedDumpRow, bool)> {
    use quorix_index::{PositionsSectionReader, PostingsSectionReader, TermDictSectionReader};
    let td = TermDictSectionReader::open(qseg.section_bytes(SectionKind::TermDictFst).expect("td"))
        .expect("td open");
    let post = PostingsSectionReader::from_qseg(qseg).expect("post open");
    let pos = PositionsSectionReader::from_qseg(qseg).expect("pos open");
    let mut out = Vec::new();
    for entry in td.directory() {
        let field = td
            .field(entry.field_id)
            .expect("field")
            .expect("some field");
        let iter = field.iter_all();
        for item in iter {
            let (term, meta) = item.expect("term");
            let pmeta = meta.to_term_posting_meta();
            let mut cursor = post.open_term_cursor(pmeta).expect("cursor");
            let mut pr = pos
                .open_term(&meta.to_term_positions_meta())
                .expect("pos term");
            let mut postings = Vec::new();
            loop {
                let d = cursor.next_doc();
                if d == quorix_index::NO_MORE_DOCS {
                    break;
                }
                let f = cursor.freq();
                pr.begin_doc(f);
                let mut occs = Vec::with_capacity(f as usize);
                for _ in 0..f {
                    let occ = pr
                        .next_occurrence()
                        .expect("next_occurrence")
                        .expect("expected occurrence");
                    occs.push(occ);
                }
                assert!(
                    pr.next_occurrence().expect("eof check").is_none(),
                    "extra occurrence left in doc {d}"
                );
                postings.push((d, f, occs));
            }
            assert!(
                cursor.error().is_none(),
                "cursor error: {:?}",
                cursor.error()
            );
            let mut l0_impacts = Vec::new();
            let mut l1_impacts = Vec::new();
            let is_postings = pmeta.container_mode == quorix_index::CONTAINER_MODE_POSTINGS;
            if meta.doc_freq >= 128 && is_postings {
                assert!(
                    pmeta.has_skip_list(),
                    "expected skip list for term {:?} (df={})",
                    String::from_utf8_lossy(&term),
                    meta.doc_freq
                );
                let mut skip = post.open_skip_list(pmeta).expect("skip");
                for l1 in skip.l1_entries() {
                    l1_impacts.push((l1.last_doc_id, l1.superblock_impacts.as_slice().to_vec()));
                }
                let mut b = 0usize;
                while let Some(w) = skip.window_for_block(b).expect("window") {
                    l0_impacts.push((w.up_to, w.impacts.to_vec()));
                    b += 1;
                }
            }
            out.push((
                (
                    entry.field_id,
                    term.to_vec(),
                    meta.doc_freq,
                    meta.total_term_freq,
                    postings,
                    l0_impacts,
                    l1_impacts,
                ),
                is_postings,
            ));
        }
    }
    out
}

fn assert_merge_matches_oracle(
    inputs: &[MergeSegmentInput],
    sources: &[SourceOracle],
    sort_spec: Option<&quorix_index::IndexSortSpec>,
    label: &str,
) {
    let dir = TempDir::new("part_b_cmp");
    let old_opts = CompactionOptions::default(); // spill_dir = None -> old push_doc / sorted_runs path
    let fast_opts = CompactionOptions::default().with_spill_dir(dir.path());

    let run = |opts: &CompactionOptions, out_seed: u8| -> Arc<QsegReader> {
        let res = match sort_spec {
            Some(spec) => {
                let keys: Vec<Vec<Vec<quorix_index::SortKeyValue>>> = inputs
                    .iter()
                    .map(|inp| {
                        let dv = quorix_index::DocValuesSectionReader::open(
                            inp.qseg.section_bytes(SectionKind::DocValues).expect("dv"),
                        )
                        .expect("dv open");
                        let col = dv.open_numeric_column(FieldId::new(3)).expect("col");
                        (0..inp.qseg.doc_count())
                            .map(|d| {
                                let v = col
                                    .iter_doc_values_i64(d)
                                    .expect("iter")
                                    .next()
                                    .unwrap_or(0);
                                vec![quorix_index::SortKeyValue::I64(v)]
                            })
                            .collect()
                    })
                    .collect();
                quorix_index::compact_segments_sorted(inputs, ulid(out_seed), spec, &keys, opts)
                    .expect("sorted compact")
            }
            None => compact_segments(inputs, ulid(out_seed), opts).expect("compact"),
        };
        match res {
            CompactionResult::Merged { writer, .. } => Arc::new(
                QsegReader::open_bytes(writer.into_bytes().expect("bytes").0).expect("open"),
            ),
            CompactionResult::AllDeleted { .. } => panic!("{label}: unexpected AllDeleted"),
        }
    };

    let (expected_inv, expected_stored, expected_roots) =
        build_expected_oracle(sources, sort_spec.is_some());
    let old_seg = run(&old_opts, 0xe1);
    let fast_seg = run(&fast_opts, 0xe1);

    for (path_name, seg) in [("old", &old_seg), ("fast", &fast_seg)] {
        let actual_inv = dump_inverted_state(seg);
        assert_eq!(
            actual_inv.len(),
            expected_inv.len(),
            "{label} ({path_name}): term count mismatch"
        );
        let mut verified_skip_terms = 0usize;
        for ((actual, is_postings), expected) in actual_inv.iter().zip(&expected_inv) {
            assert_eq!(
                (actual.0, &actual.1, actual.2, actual.3, &actual.4),
                (expected.0, &expected.1, expected.2, expected.3, &expected.4),
                "{label} ({path_name}): postings/positions mismatch for field {} term {:?}",
                expected.0,
                String::from_utf8_lossy(&expected.1)
            );
            if *is_postings && expected.2 >= 128 {
                assert_eq!(
                    (&actual.5, &actual.6),
                    (&expected.5, &expected.6),
                    "{label} ({path_name}): block-max impacts mismatch for field {} term {:?}",
                    expected.0,
                    String::from_utf8_lossy(&expected.1)
                );
                verified_skip_terms += 1;
            }
        }
        assert!(
            verified_skip_terms > 0,
            "{label} ({path_name}): expected at least one CONTAINER_MODE_POSTINGS term with skip list impacts"
        );
        if let Some(roots) = expected_roots.as_ref() {
            let bj = quorix_index::BlockJoinReader::open(
                seg.section_bytes(SectionKind::BlockJoinMeta)
                    .expect("block join section"),
            )
            .expect("open block join");
            let parents = bj.parent_bitset(0).expect("root parent bitset");
            let actual_roots: Vec<u32> = (0..seg.doc_count())
                .filter(|&d| parents.is_parent(d))
                .collect();
            assert_eq!(
                actual_roots, *roots,
                "{label} ({path_name}): nested root bits mismatch"
            );
        }
        let sec = quorix_common::SecurityContext::unrestricted();
        let reader = quorix_index::QsegSegmentReader::from_qseg(Arc::clone(seg), None, None)
            .expect("seg reader");
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("rt");
        rt.block_on(async {
            use quorix_index::SegmentReader;
            let ids: Vec<u32> = (0..seg.doc_count()).collect();
            let got = reader
                .fetch_stored_sources(&ids, &sec)
                .await
                .expect("stored");
            assert_eq!(
                got.len(),
                expected_stored.len(),
                "{label} ({path_name}): stored doc count mismatch"
            );
            for (d, (actual, expected)) in got.iter().zip(&expected_stored).enumerate() {
                assert_eq!(
                    actual.as_deref(),
                    Some(expected.as_slice()),
                    "{label} ({path_name}): stored doc {d} mismatch"
                );
            }
        });
    }

    // Exact byte-for-byte parity between old and fast paths for inverted sections and norms.
    for kind in [
        SectionKind::PositionsOffsets,
        SectionKind::Postings,
        SectionKind::TermDictFst,
        SectionKind::Norms,
    ] {
        assert_eq!(
            old_seg.section_bytes(kind),
            fast_seg.section_bytes(kind),
            "{label}: raw section bytes mismatch for {kind:?}"
        );
    }
}

#[test]
fn part_b_raw_positions_and_postings_match_input_oracle() {
    let make_specs = |seg_seed: u64, docs: u32, mode: u8| -> Vec<TermSpec> {
        let mut specs = Vec::new();
        for &(fid, with_off) in &[(1u32, false), (2u32, true)] {
            let add_list = |specs: &mut Vec<TermSpec>,
                            term: &'static str,
                            count: usize,
                            occs_per: usize,
                            salt: u64| {
                if count == 0 {
                    return;
                }
                let take = count.min(docs as usize);
                let entries: Vec<_> = (0..take)
                    .map(|i| {
                        let d = ((i * docs as usize) / take) as u32;
                        (
                            d,
                            gen_occs(seg_seed * 997 + salt + i as u64, occs_per, with_off),
                        )
                    })
                    .collect();
                specs.push((term, fid, entries));
            };
            match mode {
                0 => {
                    // Single-source only terms + exact 1, 127, 128, 129 lists.
                    add_list(&mut specs, "only_s0", 127, 1, 1);
                    add_list(&mut specs, "exact_1", 1, 1, 2);
                    add_list(&mut specs, "exact_127", 127, 1, 3);
                    add_list(&mut specs, "exact_128", 128, 1, 4);
                    add_list(&mut specs, "exact_129", 129, 1, 5);
                    add_list(&mut specs, "seam_127_2", 127, 1, 6);
                    add_list(&mut specs, "seam_128_128", 128, 1, 7);
                    add_list(&mut specs, "seam_129_127", 129, 1, 8);
                    add_list(&mut specs, "exact_2500", docs as usize, 2, 9);
                }
                1 => {
                    add_list(&mut specs, "only_s1", 129, 2, 11);
                    add_list(&mut specs, "seam_127_2", 2, 1, 12);
                    add_list(&mut specs, "seam_128_128", 128, 1, 13);
                    add_list(&mut specs, "seam_129_127", 127, 1, 14);
                    add_list(&mut specs, "exact_2500", docs as usize, 3, 15);
                }
                2 => {
                    add_list(&mut specs, "exact_2500", docs as usize, 2, 21);
                }
                _ => {
                    add_list(&mut specs, "only_last", 1, 131, 31);
                    add_list(&mut specs, "exact_2500", docs as usize, 4, 32);
                }
            }
        }
        specs
    };

    // Single 2,500-doc source covering exact 1, 127, 128, 129, and 2,500 lists.
    let single_specs = make_specs(99, 2500, 0);
    let (single_seg, single_stored) = build_part_b_segment(0x10, 2500, false, &single_specs);
    let single_live = LiveDocs::new_all_live(ulid(0x10), 2500).expect("live");
    assert_merge_matches_oracle(
        &[MergeSegmentInput::new(single_seg, single_live.clone()).expect("inp")],
        &[SourceOracle {
            seed: 0x10,
            docs: 2500,
            nested: false,
            specs: single_specs,
            stored_docs: single_stored,
            live: single_live,
        }],
        None,
        "single_source_2500",
    );

    // 4 segments summing to 2,500 docs total.
    let docs_per_seg = [700u32, 700, 700, 400];
    let mut all_live = Vec::new();
    let mut all_live_oracle = Vec::new();
    let mut with_deletes = Vec::new();
    let mut with_deletes_oracle = Vec::new();
    let mut nested_inputs = Vec::new();
    let mut nested_oracle = Vec::new();
    for (idx, &docs) in docs_per_seg.iter().enumerate() {
        let specs = make_specs(idx as u64, docs, idx as u8);
        let seed = 0x20 + idx as u8;
        let (seg, stored) = build_part_b_segment(seed, docs, false, &specs);
        let live_all = LiveDocs::new_all_live(ulid(seed), docs).expect("live");
        all_live.push(MergeSegmentInput::new(Arc::clone(&seg), live_all.clone()).expect("inp"));
        all_live_oracle.push(SourceOracle {
            seed,
            docs,
            nested: false,
            specs: specs.clone(),
            stored_docs: stored.clone(),
            live: live_all.clone(),
        });

        let mut live_del = live_all;
        if idx == 1 {
            // Partial deletes inside one segment (mixes raw path with deleted-segment path).
            live_del
                .delete_many((0..docs).filter(|d| d % 5 == 0))
                .expect("del");
        } else if idx == 3 {
            // Entire segment deleted.
            live_del.delete_many(0..docs).expect("del all");
        }
        with_deletes.push(MergeSegmentInput::new(seg, live_del.clone()).expect("inp del"));
        with_deletes_oracle.push(SourceOracle {
            seed,
            docs,
            nested: false,
            specs: specs.clone(),
            stored_docs: stored,
            live: live_del,
        });

        let nseed = 0x40 + idx as u8;
        let (nseg, nstored) = build_part_b_segment(nseed, docs, true, &specs);
        let nlive = LiveDocs::new_all_live(ulid(nseed), docs).expect("nlive");
        nested_inputs.push(MergeSegmentInput::new(nseg, nlive.clone()).expect("ninp"));
        nested_oracle.push(SourceOracle {
            seed: nseed,
            docs,
            nested: true,
            specs,
            stored_docs: nstored,
            live: nlive,
        });
    }

    assert_merge_matches_oracle(&all_live, &all_live_oracle, None, "multi_all_live");
    assert_merge_matches_oracle(
        &with_deletes,
        &with_deletes_oracle,
        None,
        "multi_with_deletes",
    );
    assert_merge_matches_oracle(&nested_inputs, &nested_oracle, None, "nested_docs");

    let sort_spec =
        quorix_index::IndexSortSpec::new(vec![quorix_index::index_sort::IndexSortField::asc(
            "sort_key",
        )])
        .expect("sort spec");
    assert_merge_matches_oracle(&all_live, &all_live_oracle, Some(&sort_spec), "index_sort");

    // Sparse 2,500-posting term across 42,500 docs (density 1/17 < dense-bitset floor 256/4096)
    // so the 20 L0 posting blocks and L1 superblock impacts are verified directly against the oracle.
    let sparse_entries_1: Vec<_> = (0..2500u32)
        .map(|i| {
            (
                i * 17,
                gen_occs(777 + i as u64, 1 + (i as usize % 3), false),
            )
        })
        .collect();
    let sparse_entries_2: Vec<_> = (0..2500u32)
        .map(|i| (i * 17, gen_occs(888 + i as u64, 1 + (i as usize % 3), true)))
        .collect();
    let sparse_specs = vec![
        ("sparse_2500", 1u32, sparse_entries_1),
        ("sparse_2500", 2u32, sparse_entries_2),
    ];
    let (sp_seg, sp_stored) = build_part_b_segment(0x60, 42_500, false, &sparse_specs);
    let sp_live = LiveDocs::new_all_live(ulid(0x60), 42_500).expect("sp live");
    assert_merge_matches_oracle(
        &[MergeSegmentInput::new(sp_seg, sp_live.clone()).expect("sp inp")],
        &[SourceOracle {
            seed: 0x60,
            docs: 42_500,
            nested: false,
            specs: sparse_specs,
            stored_docs: sp_stored,
            live: sp_live,
        }],
        None,
        "sparse_2500_impacts",
    );
}

fn build_corrupt_doc_id_segment(seed: u8, seg_doc_count: u32, bad_doc_id: u32) -> Arc<QsegReader> {
    let seg_ulid = ulid(seed);
    let mut qseg = QsegWriter::new(seg_ulid, seg_doc_count).expect("qseg writer");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 1,
            name: "body".to_owned(),
            field_type: "text".to_owned(),
            indexed: true,
            doc_values: false,
            stored: false,
            multi_valued: false,
            norms: true,
            has_positions: true,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        }],
    })
    .expect("field infos");

    let mut norms = NormsWriter::new(seg_doc_count).expect("norms");
    norms
        .add_field(FieldId::new(1), vec![1u8; seg_doc_count as usize])
        .expect("add norms");
    norms.finish_into_qseg(&mut qseg).expect("norms finish");

    // Write valid checksummed postings whose doc_id exceeds `seg_doc_count`.
    let mut postings = PostingsSectionWriter::new();
    let pis = vec![PostingInput::new(bad_doc_id, 1, 1)];
    let pmeta = postings
        .write_term_auto(
            &pis,
            true,
            bad_doc_id + 1,
            quorix_index::DenseBitsetConfig::default(),
        )
        .expect("write postings");
    let mut positions = PositionsSectionWriter::new();
    let pos_meta = positions
        .write_term(
            IndexOptions::Positions,
            std::iter::once((
                bad_doc_id,
                [PositionOccurrence::position_only(0)].as_slice(),
            )),
        )
        .expect("write positions");
    let mut td = TermDictSectionWriter::new();
    let mut fw = td
        .begin_field(1, seg_doc_count as u64)
        .expect("begin field");
    fw.add_term(
        b"bad",
        TermMeta::from(&pmeta)
            .with_positions_meta(&pos_meta)
            .expect("with pos"),
    )
    .expect("add term");
    fw.finish().expect("finish field");
    td.finish_into_qseg(&mut qseg).expect("td finish");
    postings
        .finish_into_qseg(&mut qseg)
        .expect("postings finish");
    positions
        .finish_into_qseg(&mut qseg)
        .expect("positions finish");

    let (bytes, _) = qseg.into_bytes().expect("encode");
    Arc::new(QsegReader::open_bytes(bytes).expect("open"))
}

#[test]
fn raw_and_deleted_paths_reject_out_of_range_posting_doc_id() {
    let dir = TempDir::new("corrupt_doc_id");
    let opts = CompactionOptions::default().with_spill_dir(dir.path());

    // P1: all-live segment with doc_count=1 and posting doc_id=1 paired with a second live segment.
    let bad_live = build_corrupt_doc_id_segment(0xa1, 1, 1);
    let good_live = build_part_b_segment(
        0xa2,
        2,
        false,
        &[(
            "ok",
            1,
            vec![(0, vec![PositionOccurrence::position_only(0)])],
        )],
    )
    .0;
    let err = compact_segments(
        &[
            MergeSegmentInput::new(bad_live, LiveDocs::new_all_live(ulid(0xa1), 1).expect("l1"))
                .expect("i1"),
            MergeSegmentInput::new(
                good_live,
                LiveDocs::new_all_live(ulid(0xa2), 2).expect("l2"),
            )
            .expect("i2"),
        ],
        ulid(0xa3),
        &opts,
    )
    .unwrap_err();
    assert!(
        matches!(err, quorix_common::QuorixError::StorageCorruption { .. }),
        "expected StorageCorruption on raw path, got {err:?}"
    );

    // Older P2: deleted segment (non-raw path) with doc_count=2 and posting doc_id=2.
    let bad_del = build_corrupt_doc_id_segment(0xa4, 2, 2);
    let mut live_del = LiveDocs::new_all_live(ulid(0xa4), 2).expect("ld");
    live_del.delete(0).expect("del 0");
    let err = compact_segments(
        &[MergeSegmentInput::new(bad_del, live_del).expect("id")],
        ulid(0xa5),
        &opts,
    )
    .unwrap_err();
    assert!(
        matches!(err, quorix_common::QuorixError::StorageCorruption { .. }),
        "expected StorageCorruption on deleted path, got {err:?}"
    );
}

fn build_raw_positions_section(payload: &[u8]) -> Vec<u8> {
    let checksum = xxhash_rust::xxh3::xxh3_64(payload);
    let header = quorix_index::PositionsHeader::new(1, checksum).to_le_bytes();
    let mut out = Vec::with_capacity(header.len() + payload.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(payload);
    out
}

#[test]
fn append_term_raw_checks_position_and_offset_overflow_per_doc() {
    use quorix_index::{
        Bp128Codec, PositionsError, PositionsSectionReader, TermPositionsMeta, encode_varint_u32,
    };
    let dir = TempDir::new("pos_overflow");

    const HDR: u64 = 32;
    // 1. Varint tail: pos_deltas = [u32::MAX, 1] in a single doc (tf=2) -> PositionOverflow.
    let mut pos_tail = Vec::new();
    encode_varint_u32(u32::MAX, &mut pos_tail);
    encode_varint_u32(1, &mut pos_tail);
    let sec_bytes = build_raw_positions_section(&pos_tail);
    let reader = PositionsSectionReader::open(&sec_bytes).expect("open pos");
    let meta = TermPositionsMeta {
        index_options: IndexOptions::Positions,
        total_term_freq: 2,
        pos_offset: HDR,
        pos_len: pos_tail.len() as u64,
        start_offsets_offset: 0,
        start_offsets_len: 0,
        len_offsets_offset: 0,
        len_offsets_len: 0,
    };
    let mut out_w = PositionsSectionWriter::with_spill_file(quorix_index::TempFileGuard::new(
        temp_section_path(dir.path(), ulid(0xb1), "positions"),
    ))
    .expect("out_w");
    let mut stream = out_w.begin_term(IndexOptions::Positions).expect("begin");
    assert_eq!(
        stream.append_term_raw(&reader, &meta, 0, 0, &[2]),
        Err(PositionsError::PositionOverflow)
    );
    drop(stream);
    drop(out_w);

    // 2. Two separate docs each with [u32::MAX] (tf=[1, 1]) MUST succeed because prev_pos resets.
    let mut two_doc_tail = Vec::new();
    encode_varint_u32(u32::MAX, &mut two_doc_tail);
    encode_varint_u32(u32::MAX, &mut two_doc_tail);
    let sec_two = build_raw_positions_section(&two_doc_tail);
    let reader_two = PositionsSectionReader::open(&sec_two).expect("open two");
    let meta_two = TermPositionsMeta {
        index_options: IndexOptions::Positions,
        total_term_freq: 2,
        pos_offset: HDR,
        pos_len: two_doc_tail.len() as u64,
        start_offsets_offset: 0,
        start_offsets_len: 0,
        len_offsets_offset: 0,
        len_offsets_len: 0,
    };
    let mut out_ok = PositionsSectionWriter::with_spill_file(quorix_index::TempFileGuard::new(
        temp_section_path(dir.path(), ulid(0xb2), "positions"),
    ))
    .expect("out_ok");
    let mut stream_ok = out_ok
        .begin_term(IndexOptions::Positions)
        .expect("begin ok");
    stream_ok
        .append_term_raw(&reader_two, &meta_two, 0, 1, &[1, 1])
        .expect("doc boundary reset must succeed");
    stream_ok.finish().expect("finish ok");

    // 3. Varint tail: start_delta=u32::MAX, span_len=1 -> OffsetOverflow (start + span_len).
    let mut payload_off = Vec::new();
    let pos_off = 0u64;
    encode_varint_u32(0, &mut payload_off);
    encode_varint_u32(0, &mut payload_off);
    let pos_len = payload_off.len() as u64;
    let start_off = payload_off.len() as u64;
    encode_varint_u32(u32::MAX, &mut payload_off);
    encode_varint_u32(0, &mut payload_off);
    let start_len = payload_off.len() as u64 - start_off;
    let len_off = payload_off.len() as u64;
    encode_varint_u32(1, &mut payload_off);
    encode_varint_u32(0, &mut payload_off);
    let len_len = payload_off.len() as u64 - len_off;
    let sec_off = build_raw_positions_section(&payload_off);
    let reader_off = PositionsSectionReader::open(&sec_off).expect("open off");
    let meta_off = TermPositionsMeta {
        index_options: IndexOptions::Offsets,
        total_term_freq: 2,
        pos_offset: HDR + pos_off,
        pos_len,
        start_offsets_offset: HDR + start_off,
        start_offsets_len: start_len,
        len_offsets_offset: HDR + len_off,
        len_offsets_len: len_len,
    };
    let mut out_off = PositionsSectionWriter::with_spill_file(quorix_index::TempFileGuard::new(
        temp_section_path(dir.path(), ulid(0xb3), "positions"),
    ))
    .expect("out_off");
    let mut stream_off = out_off
        .begin_term(IndexOptions::Offsets)
        .expect("begin off");
    assert_eq!(
        stream_off.append_term_raw(&reader_off, &meta_off, 0, 0, &[2]),
        Err(PositionsError::OffsetOverflow)
    );
    drop(stream_off);
    drop(out_off);

    // 4. Unaligned full 128-occ BP128 block (blk_len == 1 after prefix doc) with [u32::MAX, 1, ...].
    let codec = Bp128Codec::new();
    let mut vals = [0u32; 128];
    vals[0] = u32::MAX;
    vals[1] = 1;
    let mut packed = [0u8; 1 + 128 * 4];
    let (bw, written) = codec.pack_raw(&vals, &mut packed[1..]).expect("pack");
    packed[0] = bw;
    let sec_blk = build_raw_positions_section(&packed[..1 + written]);
    let reader_blk = PositionsSectionReader::open(&sec_blk).expect("open blk");
    let meta_blk = TermPositionsMeta {
        index_options: IndexOptions::Positions,
        total_term_freq: 128,
        pos_offset: HDR,
        pos_len: (1 + written) as u64,
        start_offsets_offset: 0,
        start_offsets_len: 0,
        len_offsets_offset: 0,
        len_offsets_len: 0,
    };
    let mut out_blk = PositionsSectionWriter::with_spill_file(quorix_index::TempFileGuard::new(
        temp_section_path(dir.path(), ulid(0xb4), "positions"),
    ))
    .expect("out_blk");
    let mut stream_blk = out_blk
        .begin_term(IndexOptions::Positions)
        .expect("begin blk");
    // Prefix 1 occurrence so blk_len == 1 and the 128-occ block takes the decoded unaligned path.
    stream_blk
        .push_doc(0, &[PositionOccurrence::position_only(0)])
        .expect("prefix");
    assert_eq!(
        stream_blk.append_term_raw(&reader_blk, &meta_blk, 1, 1, &[128]),
        Err(PositionsError::PositionOverflow)
    );
}
