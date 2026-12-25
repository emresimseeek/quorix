//! Crash-injection and routing integration tests for node-local shard file splitting.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use quorix_cli::split_files::{
    SPLIT_COMPLETE_MARKER, SPLIT_COMPLETE_TEMP, SplitOptions, SplitRecoveryOutcome, SplitStep,
    finish_or_undo_split, finish_or_undo_split_with_hook, recover_split_dirs, split_shard_files,
    split_shard_files_with_hook,
};
use quorix_common::{
    FieldId, FixedBitset, IndexUuid, PrimaryTerm, QuorixError, SegmentUlid, SeqNo, ShardMath,
};
use quorix_index::qseg::{FieldInfoEntry, FieldInfosProto, QsegReader, QsegWriter, SectionKind};
use quorix_index::{
    BlockJoinReader, BlockJoinWriter, DocValuesSectionWriter, IdEntry, IdPrimaryIndexReader,
    IdPrimaryIndexWriter, LiveDocs, del_filename,
};
use quorix_storage::{
    CommitMeta, SegmentFileRef, WAL_BLOCK_SIZE, WalRecord, WalWriteCursor, commit_meta_filename,
    decode_commit_meta, encode_commit_meta, parse_commit_meta_filename, wal_alloc_temp_filename,
    wal_segment_filename,
};

const ROUTING_FIELD: &str = "_quorix_routing";

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quorix-split-files-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone)]
struct DocSpec {
    id: String,
    routing: Option<String>,
    version: u64,
    seq_no: u64,
    term: u64,
    deleted: bool,
    /// Number of nested child docs (0 = plain doc). When `has_grandchild` is true, adds one
    /// extra depth-2 doc immediately before the first depth-1 child.
    children: usize,
    has_grandchild: bool,
}

impl DocSpec {
    fn plain(id: &str, routing: Option<&str>, seq_no: u64, version: u64, term: u64) -> Self {
        Self {
            id: id.to_owned(),
            routing: routing.map(str::to_owned),
            version,
            seq_no,
            term,
            deleted: false,
            children: 0,
            has_grandchild: false,
        }
    }

    fn deleted(mut self) -> Self {
        self.deleted = true;
        self
    }

    fn with_nested(mut self, children: usize, has_grandchild: bool) -> Self {
        self.children = children;
        self.has_grandchild = has_grandchild;
        self
    }
}

fn build_segment(
    source_dir: &Path,
    ulid_byte: u8,
    docs: &[DocSpec],
    include_routing_field: bool,
    attach_qvec: bool,
) -> SegmentFileRef {
    let ulid = SegmentUlid::from_bytes([ulid_byte; 16]);
    let mut doc_count = 0u32;
    let mut root_bits_vec = Vec::new();
    let mut level1_bits_vec = Vec::new();
    let mut has_nested = false;
    let mut has_deep_nested = false;
    let mut deleted_docs = Vec::new();
    let mut routing_col: Vec<Option<Vec<u8>>> = Vec::new();
    let mut id_writer = IdPrimaryIndexWriter::with_capacity(docs.len());

    for spec in docs {
        if spec.children > 0 {
            has_nested = true;
        }
        let block_start = doc_count;
        if spec.has_grandchild && spec.children > 0 {
            has_deep_nested = true;
            root_bits_vec.push(false);
            level1_bits_vec.push(false);
            routing_col.push(None);
            doc_count += 1;
        }
        for _ in 0..spec.children {
            root_bits_vec.push(false);
            level1_bits_vec.push(true);
            routing_col.push(None);
            doc_count += 1;
        }
        let parent_doc = doc_count;
        root_bits_vec.push(true);
        level1_bits_vec.push(true);
        routing_col.push(spec.routing.as_ref().map(|r| r.as_bytes().to_vec()));
        doc_count += 1;

        id_writer
            .add(
                spec.id.clone(),
                IdEntry::new(
                    parent_doc,
                    spec.version,
                    SeqNo::new(spec.seq_no).expect("seq"),
                    PrimaryTerm::new(spec.term),
                )
                .expect("id entry"),
            )
            .expect("add id");

        if spec.deleted {
            for d in block_start..=parent_doc {
                deleted_docs.push(d);
            }
        }
    }

    let mut writer = QsegWriter::new(ulid, doc_count).expect("qseg writer");
    let fields = if include_routing_field {
        vec![FieldInfoEntry {
            field_id: 1,
            name: ROUTING_FIELD.to_owned(),
            field_type: "keyword".to_owned(),
            multi_valued: false,
            indexed: false,
            doc_values: true,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        }]
    } else {
        Vec::new()
    };
    writer
        .add_field_infos(&FieldInfosProto {
            fields,
            schema_version: 1,
        })
        .expect("field infos");
    id_writer.write_to_qseg(&mut writer).expect("id index");

    if include_routing_field {
        let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
        let refs: Vec<Option<&[u8]>> = routing_col.iter().map(|v| v.as_deref()).collect();
        dv.add_sorted_keyword_column(FieldId::new(1), &refs)
            .expect("routing column");
        dv.write_to_qseg(&mut writer).expect("write dv");
    }

    if has_nested {
        let mut root_bits = FixedBitset::new_empty(doc_count);
        for (doc_id, &is_root) in root_bits_vec.iter().enumerate() {
            if is_root {
                root_bits.set(doc_id as u32);
            }
        }
        let mut bj = BlockJoinWriter::from_root_bitset(root_bits).expect("bj writer");
        if has_deep_nested {
            let mut l1 = FixedBitset::new_empty(doc_count);
            for (doc_id, &is_l1) in level1_bits_vec.iter().enumerate() {
                if is_l1 {
                    l1.set(doc_id as u32);
                }
            }
            bj.add_nested_level_bitset(l1).expect("nested level 1");
        }
        bj.write_to_qseg(&mut writer).expect("write bj");
    }

    let (qseg_bytes, summary) = writer.into_bytes().expect("qseg bytes");
    let qseg_name = format!("seg_{ulid}.qseg");
    fs::write(source_dir.join(&qseg_name), &qseg_bytes).expect("write qseg");

    let mut seg_ref = SegmentFileRef::new(
        ulid,
        qseg_name,
        doc_count,
        doc_count - deleted_docs.len() as u32,
        summary.file_len,
    )
    .with_qseg_file_xxh3_128(summary.file_xxh3_128.to_le_bytes());

    if attach_qvec {
        let qvec_name = format!("seg_{ulid}.qvec");
        fs::write(source_dir.join(&qvec_name), vec![0x7Eu8; 4096]).expect("write qvec");
        seg_ref = seg_ref.with_qvec_filename(qvec_name);
    }

    if !deleted_docs.is_empty() {
        let mut live = LiveDocs::new_all_live(ulid, doc_count).expect("live docs");
        for d in deleted_docs {
            live.delete(d).expect("delete doc");
        }
        live.set_del_gen(3);
        let (bytes, _) = live.encode_bytes().expect("encode del");
        let name = del_filename(ulid, 3);
        fs::write(source_dir.join(&name), bytes).expect("write del");
        seg_ref = seg_ref.with_del_filename(name, 3);
    }

    seg_ref
}

fn write_commit(
    dir: &Path,
    uuid: IndexUuid,
    commit_gen: u64,
    term: u64,
    max_seq_no: i64,
    global_checkpoint: Option<i64>,
    segments: Vec<SegmentFileRef>,
) {
    let mut meta = CommitMeta::new(
        commit_gen,
        *uuid.as_bytes(),
        PrimaryTerm::new(term),
        SeqNo::from_raw(max_seq_no).expect("local checkpoint"),
        SeqNo::from_raw(max_seq_no).expect("max_seq_no"),
        1, // the oldest write-ahead log generation
        segments,
    );
    if let Some(gc) = global_checkpoint {
        meta = meta.with_global_checkpoint(SeqNo::from_raw(gc).expect("global checkpoint"));
    }
    let bytes = encode_commit_meta(&meta).expect("encode commit");
    fs::write(dir.join(commit_meta_filename(commit_gen)), bytes).expect("write commit");
}

fn write_wal_segment(
    dir: &Path,
    uuid: IndexUuid,
    wal_gen: u64,
    initial_lsn: u64,
    recs: &[WalRecord],
) {
    let wal_dir = dir.join("wal");
    fs::create_dir_all(&wal_dir).expect("wal dir");
    let mut cursor = WalWriteCursor::new(
        *uuid.as_bytes(),
        wal_gen,
        initial_lsn,
        (WAL_BLOCK_SIZE * 4) as u64,
    )
    .expect("cursor");
    let frames = cursor.encode_records(1, recs).expect("encode wal");
    let mut data = vec![0u8; WAL_BLOCK_SIZE * 4];
    for frame in frames {
        let off = frame.plan.ctx.frame_offset as usize;
        data[off..off + frame.bytes.len()].copy_from_slice(&frame.bytes);
    }
    fs::write(wal_dir.join(wal_segment_filename(wal_gen)), data).expect("write wal");
}

fn read_commit(dir: &Path) -> CommitMeta {
    let mut gens = Vec::new();
    for entry in fs::read_dir(dir).expect("read dir") {
        if let Some(g) = entry
            .expect("entry")
            .file_name()
            .to_str()
            .and_then(parse_commit_meta_filename)
        {
            gens.push(g);
        }
    }
    gens.sort_unstable();
    let latest = *gens.last().expect("commit present");
    let bytes = fs::read(dir.join(commit_meta_filename(latest))).expect("read commit");
    decode_commit_meta(&bytes).expect("decode commit")
}

#[derive(Debug, PartialEq, Eq)]
struct LiveDocInfo {
    seq_no: i64,
    version: u64,
    primary_term: u64,
    live_block_docs: usize,
}

/// Collects every live root document and its live block size from a shard directory.
fn collect_live_docs(shard_dir: &Path) -> BTreeMap<String, LiveDocInfo> {
    let meta = read_commit(shard_dir);
    let mut out = BTreeMap::new();
    for seg_ref in &meta.segments {
        let ulid = seg_ref.ulid().expect("ulid");
        let qseg =
            QsegReader::open_path_mmap(&shard_dir.join(&seg_ref.qseg_filename)).expect("qseg");
        let live = match &seg_ref.del_filename {
            Some(name) => {
                let bytes = fs::read(shard_dir.join(name)).expect("del");
                let (live, _) = LiveDocs::decode_bytes(&bytes).expect("decode del");
                assert_eq!(live.del_gen(), seg_ref.del_gen);
                live
            }
            None => LiveDocs::new_all_live(ulid, qseg.doc_count()).expect("all live"),
        };
        assert_eq!(live.live_doc_count(), seg_ref.live_doc_count);

        let bj = qseg
            .section_entry(SectionKind::BlockJoinMeta)
            .map(|_| BlockJoinReader::open_from_qseg(&qseg).expect("bj"));
        let l0 = bj.as_ref().and_then(|b| b.parent_bitset(0));
        let ids = IdPrimaryIndexReader::from_qseg(&qseg).expect("ids");

        let mut seen_live_in_seg = 0u32;
        for item in ids.iter() {
            let (id, entry) = item.expect("id entry");
            let range = match &l0 {
                Some(pb) => pb.block_range(entry.doc_id).expect("block range"),
                None => entry.doc_id..=entry.doc_id,
            };
            let live_in_block = range.filter(|&d| live.is_live(d)).count();
            seen_live_in_seg += live_in_block as u32;
            if live_in_block > 0 {
                assert!(
                    out.insert(
                        id.to_owned(),
                        LiveDocInfo {
                            seq_no: entry.seq_no.as_i64(),
                            version: entry.version,
                            primary_term: entry.primary_term.as_u64(),
                            live_block_docs: live_in_block,
                        },
                    )
                    .is_none(),
                    "duplicate live document {id} inside shard"
                );
            }
        }
        assert_eq!(seen_live_in_seg, seg_ref.live_doc_count);
    }
    out
}

fn assert_clean_split_layout(index_dir: &Path, number_of_shards: u32) {
    assert!(!index_dir.join(SPLIT_COMPLETE_MARKER).exists());
    assert!(!index_dir.join(SPLIT_COMPLETE_TEMP).exists());
    assert!(!index_dir.join("0.old").exists());
    for n in 0..number_of_shards {
        assert!(index_dir.join(n.to_string()).is_dir());
        assert!(!index_dir.join(format!("{n}.tmp")).exists());
        assert!(index_dir.join(n.to_string()).join("wal").is_dir());
    }
}

fn assert_union_matches_source(
    index_dir: &Path,
    number_of_shards: u32,
    expected: &BTreeMap<String, LiveDocInfo>,
    owner_of: impl Fn(&str) -> u32,
) {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for n in 0..number_of_shards {
        let shard_docs = collect_live_docs(&index_dir.join(n.to_string()));
        for (id, info) in shard_docs {
            assert_eq!(
                owner_of(&id),
                n,
                "document {id} landed in shard {n}, expected {}",
                owner_of(&id)
            );
            assert_eq!(expected.get(&id), Some(&info), "metadata changed for {id}");
            assert!(
                seen.insert(id.clone()),
                "document {id} duplicated across shards"
            );
        }
    }
    let expected_keys: BTreeSet<String> = expected.keys().cloned().collect();
    assert_eq!(seen, expected_keys, "document set mismatch after split");
}

fn make_rich_source(
    index_dir: &Path,
    uuid: IndexUuid,
) -> (
    BTreeMap<String, Option<String>>,
    BTreeMap<String, LiveDocInfo>,
) {
    let source = index_dir.join("0");
    fs::create_dir_all(source.join("wal")).expect("source wal");

    let seg1_docs = vec![
        DocSpec::plain("doc-a", None, 0, 1, 2),
        DocSpec::plain("doc-b", Some("tenant-1"), 1, 3, 2),
        DocSpec::plain("doc-c", Some("tenant-2"), 2, 1, 2).deleted(),
        DocSpec::plain("doc-nested", Some("tenant-1"), 3, 4, 2).with_nested(2, true),
    ];
    let seg2_docs = vec![
        DocSpec::plain("doc-d", None, 4, 2, 2),
        DocSpec::plain("doc-e", Some("tenant-3"), 5, 1, 2),
        DocSpec::plain("doc-nested-del", None, 6, 1, 2)
            .with_nested(1, false)
            .deleted(),
    ];

    let s1 = build_segment(&source, 1, &seg1_docs, true, true);
    let s2 = build_segment(&source, 2, &seg2_docs, true, false);
    write_commit(&source, uuid, 7, 2, 6, Some(5), vec![s1, s2]);
    // Flushed WAL record (seq 6 <= max_seq_no 6) must be accepted.
    write_wal_segment(
        &source,
        uuid,
        1,
        1,
        &[WalRecord::index(
            SeqNo::new(6).expect("seq"),
            PrimaryTerm::new(2),
            2,
            None,
            "doc-nested-del",
            b"{}".to_vec(),
        )],
    );

    let routing_by_id: BTreeMap<String, Option<String>> = seg1_docs
        .iter()
        .chain(seg2_docs.iter())
        .map(|d| (d.id.clone(), d.routing.clone()))
        .collect();
    let expected = collect_live_docs(&source);
    (routing_by_id, expected)
}

#[test]
fn split_routes_custom_partitioned_nested_and_preserves_metadata_and_inodes() {
    let tmp = TempDir::new("routing-nested");
    let uuid = IndexUuid::from_bytes([0x11; 16]);
    let (routing_by_id, expected) = make_rich_source(&tmp.0, uuid);
    let source = tmp.0.join("0");
    let math = ShardMath {
        routing_num_shards: 16,
        routing_factor: 4,
        partition_size: 2,
    };

    // Hold an mmap reader open across the split and removal of 0.old.
    let source_meta = read_commit(&source);
    let pinned_qseg =
        QsegReader::open_path_mmap(&source.join(&source_meta.segments[0].qseg_filename))
            .expect("pin mmap");
    #[cfg(unix)]
    let source_qseg_ino = {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(source.join(&source_meta.segments[0].qseg_filename))
            .expect("meta")
            .ino()
    };

    let report = split_shard_files(
        &source,
        SplitOptions {
            number_of_shards: 4,
            math,
            source_closed: true,
            expected_uuid: Some(uuid),
        },
    )
    .expect("split");

    assert_eq!(report.number_of_shards, 4);
    assert!(report.hard_linked_files > 0);
    assert_eq!(report.copied_files, 0);
    assert_clean_split_layout(&tmp.0, 4);

    // Pinned mmap from the pre-split source remains readable after 0.old is removed.
    assert!(
        pinned_qseg
            .section_entry(SectionKind::IdPrimaryIndex)
            .is_some()
    );

    // Every shard commit inherits max_seq_no, global_checkpoint, primary_term, and min_wal_gen = 1.
    for n in 0..4 {
        let meta = read_commit(&tmp.0.join(n.to_string()));
        assert_eq!(meta.max_seq_no.as_i64(), 6);
        assert_eq!(meta.local_checkpoint.as_i64(), 6);
        assert_eq!(meta.global_checkpoint.map(SeqNo::as_i64), Some(5));
        assert_eq!(meta.primary_term.as_u64(), 2);
        assert_eq!(meta.min_wal_gen, 1);
    }

    assert_union_matches_source(&tmp.0, 4, &expected, |id| {
        math.doc_shard(id, routing_by_id[id].as_deref())
    });

    // Hard-linked .qseg shares the source inode on Unix.
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let seg0_name = &source_meta.segments[0].qseg_filename;
        let owner = math.doc_shard("doc-nested", Some("tenant-1"));
        let linked_ino = fs::metadata(tmp.0.join(owner.to_string()).join(seg0_name))
            .expect("linked meta")
            .ino();
        assert_eq!(linked_ino, source_qseg_ino);
    }
}

#[test]
fn split_copy_fallback_uses_distinct_inodes() {
    let tmp = TempDir::new("copy-fallback");
    let uuid = IndexUuid::from_bytes([0x22; 16]);
    let (routing_by_id, expected) = make_rich_source(&tmp.0, uuid);
    let math = ShardMath {
        routing_num_shards: 6,
        routing_factor: 2,
        partition_size: 1,
    };

    let report = split_shard_files_with_hook(
        &tmp.0.join("0"),
        SplitOptions {
            number_of_shards: 3,
            math,
            source_closed: true,
            expected_uuid: Some(uuid),
        },
        true,
        &mut |_| Ok(()),
    )
    .expect("copy split");

    assert_eq!(report.hard_linked_files, 0);
    assert!(report.copied_files > 0);
    assert_clean_split_layout(&tmp.0, 3);
    assert_union_matches_source(&tmp.0, 3, &expected, |id| {
        math.doc_shard(id, routing_by_id[id].as_deref())
    });
}

#[test]
fn split_single_document_leaves_other_shards_empty() {
    let tmp = TempDir::new("single-doc");
    let uuid = IndexUuid::from_bytes([0x33; 16]);
    let source = tmp.0.join("0");
    fs::create_dir_all(source.join("wal")).expect("wal dir");
    let seg = build_segment(
        &source,
        1,
        &[DocSpec::plain("only-doc", None, 9, 5, 3)],
        false,
        false,
    );
    write_commit(&source, uuid, 2, 3, 9, None, vec![seg]);
    let expected = collect_live_docs(&source);
    let math = ShardMath {
        routing_num_shards: 6,
        routing_factor: 2,
        partition_size: 1,
    };
    let report = split_shard_files(
        &source,
        SplitOptions {
            number_of_shards: 3,
            math,
            source_closed: true,
            expected_uuid: Some(uuid),
        },
    )
    .expect("split single doc");

    let owner = math.doc_shard("only-doc", None) as usize;
    for n in 0..3 {
        if n == owner {
            assert_eq!(report.shard_segments[n], 1);
            assert_eq!(report.shard_live_docs[n], 1);
        } else {
            assert_eq!(report.shard_segments[n], 0);
            assert_eq!(report.shard_live_docs[n], 0);
            assert!(read_commit(&tmp.0.join(n.to_string())).segments.is_empty());
        }
    }
    assert_clean_split_layout(&tmp.0, 3);
    assert_union_matches_source(&tmp.0, 3, &expected, |_| owner as u32);
}

#[test]
fn split_opens_10x_layout_without_routing_or_block_join_or_global_checkpoint() {
    let tmp = TempDir::new("v10x-source");
    let uuid = IndexUuid::from_bytes([0x44; 16]);
    let source = tmp.0.join("0");
    fs::create_dir_all(source.join("wal")).expect("wal dir");
    let seg = build_segment(
        &source,
        1,
        &[
            DocSpec::plain("old-1", None, 0, 1, 1),
            DocSpec::plain("old-2", None, 1, 2, 1),
            DocSpec::plain("old-3", None, 2, 1, 1),
        ],
        false,
        false,
    );
    write_commit(&source, uuid, 1, 1, 2, None, vec![seg]);
    write_wal_segment(
        &source,
        uuid,
        1,
        1,
        &[WalRecord::index(
            SeqNo::new(2).expect("seq"),
            PrimaryTerm::INITIAL,
            1,
            None,
            "old-3",
            b"{}".to_vec(),
        )],
    );
    let expected = collect_live_docs(&source);
    let math = ShardMath {
        routing_num_shards: 4,
        routing_factor: 2,
        partition_size: 1,
    };
    split_shard_files(
        &source,
        SplitOptions {
            number_of_shards: 2,
            math,
            source_closed: true,
            expected_uuid: None,
        },
    )
    .expect("split 1.0.x source");

    assert_clean_split_layout(&tmp.0, 2);
    assert_union_matches_source(&tmp.0, 2, &expected, |id| math.doc_shard(id, None));
}

#[test]
fn split_refuses_when_preconditions_fail() {
    let uuid = IndexUuid::from_bytes([0x55; 16]);
    let math = ShardMath {
        routing_num_shards: 4,
        routing_factor: 2,
        partition_size: 1,
    };
    let opts = SplitOptions {
        number_of_shards: 2,
        math,
        source_closed: true,
        expected_uuid: Some(uuid),
    };

    // Open writer refused.
    let tmp = TempDir::new("precond-open");
    let (_, _) = make_rich_source(&tmp.0, uuid);
    assert!(
        split_shard_files(
            &tmp.0.join("0"),
            SplitOptions {
                source_closed: false,
                ..opts
            },
        )
        .is_err()
    );

    // Missing commit refused.
    let tmp = TempDir::new("precond-nocommit");
    fs::create_dir_all(tmp.0.join("0/wal")).expect("wal dir");
    assert!(split_shard_files(&tmp.0.join("0"), opts).is_err());

    // Unflushed WAL record refused (LSN 2 continues cleanly after gen 1's LSN 1).
    let tmp = TempDir::new("precond-unflushed");
    let _ = make_rich_source(&tmp.0, uuid);
    write_wal_segment(
        &tmp.0.join("0"),
        uuid,
        2,
        2,
        &[WalRecord::index(
            SeqNo::new(99).expect("seq"),
            PrimaryTerm::new(2),
            1,
            None,
            "unflushed",
            b"{}".to_vec(),
        )],
    );
    assert!(split_shard_files(&tmp.0.join("0"), opts).is_err());

    // Orphan wal_alloc_*.tmp refused.
    let tmp = TempDir::new("precond-waltmp");
    let _ = make_rich_source(&tmp.0, uuid);
    fs::write(
        tmp.0.join("0/wal").join(wal_alloc_temp_filename(1)),
        b"partial",
    )
    .expect("wal tmp");
    assert!(split_shard_files(&tmp.0.join("0"), opts).is_err());

    // Corrupt WAL frame refused.
    let tmp = TempDir::new("precond-corruptwal");
    let _ = make_rich_source(&tmp.0, uuid);
    fs::write(
        tmp.0.join("0/wal").join(wal_segment_filename(2)),
        vec![0xFFu8; WAL_BLOCK_SIZE],
    )
    .expect("bad wal");
    assert!(split_shard_files(&tmp.0.join("0"), opts).is_err());

    // Mismatched routing math refused.
    let tmp = TempDir::new("precond-math");
    let _ = make_rich_source(&tmp.0, uuid);
    assert!(
        split_shard_files(
            &tmp.0.join("0"),
            SplitOptions {
                math: ShardMath {
                    routing_num_shards: 6,
                    routing_factor: 2,
                    partition_size: 1,
                },
                ..opts
            },
        )
        .is_err()
    );

    // Recycled stale prior-generation frame (LSN <= committed LSN with trailer checksum mismatch)
    // at EOF is accepted; a higher-LSN frame with a trailer mismatch is still rejected.
    let make_wal_with_stale_tail = |tag: &str, stale_lsn: u64| {
        let tmp = TempDir::new(tag);
        let _ = make_rich_source(&tmp.0, uuid);
        let wal_dir = tmp.0.join("0/wal");
        let valid_rec = WalRecord::index(
            SeqNo::new(1).expect("seq"),
            PrimaryTerm::new(1),
            1,
            None,
            "flushed-rec",
            b"{}".to_vec(),
        );
        let mut cursor = WalWriteCursor::new(*uuid.as_bytes(), 2, 2, (WAL_BLOCK_SIZE * 4) as u64)
            .expect("valid cursor");
        let frames = cursor
            .encode_records(1, &[valid_rec])
            .expect("encode valid");
        let mut data = vec![0u8; WAL_BLOCK_SIZE * 4];
        let mut end = 0usize;
        for frame in frames {
            let off = frame.plan.ctx.frame_offset as usize;
            data[off..off + frame.bytes.len()].copy_from_slice(&frame.bytes);
            end = end.max(off + frame.bytes.len());
        }
        let stale_rec = WalRecord::index(
            SeqNo::new(0).expect("seq"),
            PrimaryTerm::new(1),
            1,
            None,
            "stale-rec",
            b"{}".to_vec(),
        );
        let mut stale_cursor =
            WalWriteCursor::new(*uuid.as_bytes(), 1, stale_lsn, (WAL_BLOCK_SIZE * 4) as u64)
                .expect("stale cursor");
        let stale_frames = stale_cursor
            .encode_records(1, &[stale_rec])
            .expect("encode stale");
        let stale_frame = &stale_frames[0];
        let stale_len = stale_frame.bytes.len();
        data[end..end + stale_len].copy_from_slice(&stale_frame.bytes);
        // Flip a byte inside the trailer checksum so decode hits TrailerChecksumMismatch.
        data[end + stale_len - 1] ^= 0xFF;
        fs::write(wal_dir.join(wal_segment_filename(2)), data).expect("write wal with tail");
        tmp
    };

    let tmp_ok = make_wal_with_stale_tail("precond-recycled-eof", 1);
    assert!(
        split_shard_files(&tmp_ok.0.join("0"), opts).is_ok(),
        "recycled stale trailer mismatch at EOF with lsn <= prev must be accepted"
    );
    let tmp_bad = make_wal_with_stale_tail("precond-corrupt-tail", 99);
    assert!(
        split_shard_files(&tmp_bad.0.join("0"), opts).is_err(),
        "corrupt frame with lsn > prev must still be rejected"
    );
}

#[test]
fn crash_at_every_step_recovers_complete_old_or_new_layout() {
    let uuid = IndexUuid::from_bytes([0x66; 16]);
    let math = ShardMath {
        routing_num_shards: 6,
        routing_factor: 2,
        partition_size: 1,
    };
    let opts = SplitOptions {
        number_of_shards: 3,
        math,
        source_closed: true,
        expected_uuid: Some(uuid),
    };

    // Record the exact step trace of a full split.
    let probe = TempDir::new("crash-probe");
    let _ = make_rich_source(&probe.0, uuid);
    let mut trace = Vec::new();
    split_shard_files_with_hook(&probe.0.join("0"), opts, false, &mut |step| {
        trace.push(step);
        Ok(())
    })
    .expect("probe split");
    assert!(!trace.is_empty());

    let marker_rename_idx = trace
        .iter()
        .position(|s| *s == SplitStep::RenameMarker)
        .expect("marker rename in trace");
    let remove_marker_idx = trace
        .iter()
        .position(|s| *s == SplitStep::RemoveMarker)
        .expect("marker remove in trace");

    for stop_at in 0..trace.len() {
        let tmp = TempDir::new(&format!("crash-{stop_at}"));
        let (routing_by_id, expected) = make_rich_source(&tmp.0, uuid);
        let mut idx = 0usize;
        let err = split_shard_files_with_hook(&tmp.0.join("0"), opts, false, &mut |_| {
            let cur = idx;
            idx += 1;
            if cur == stop_at {
                Err(QuorixError::Io {
                    reason: format!("injected crash at step {cur}"),
                    caused_by: None,
                })
            } else {
                Ok(())
            }
        })
        .expect_err("must stop at injected step");
        assert!(matches!(err, QuorixError::Io { .. }));

        let outcome = finish_or_undo_split(&tmp.0).expect("recover split");
        if stop_at < marker_rename_idx {
            assert!(
                matches!(
                    outcome,
                    SplitRecoveryOutcome::Undone | SplitRecoveryOutcome::NothingToDo
                ),
                "step {stop_at}: expected undo before marker rename, got {outcome:?}"
            );
            assert!(!tmp.0.join("1").exists());
            assert!(!tmp.0.join("2").exists());
            assert!(!tmp.0.join("0.tmp").exists());
            assert!(!tmp.0.join(SPLIT_COMPLETE_TEMP).exists());
            assert_eq!(collect_live_docs(&tmp.0.join("0")), expected);
        } else if stop_at < remove_marker_idx {
            assert_eq!(
                outcome,
                SplitRecoveryOutcome::Finished {
                    number_of_shards: 3
                },
                "step {stop_at}: expected finish after marker rename"
            );
            assert_clean_split_layout(&tmp.0, 3);
            assert_union_matches_source(&tmp.0, 3, &expected, |id| {
                math.doc_shard(id, routing_by_id[id].as_deref())
            });
        } else {
            // Marker was already removed; layout is already complete.
            assert_eq!(outcome, SplitRecoveryOutcome::NothingToDo);
            assert_clean_split_layout(&tmp.0, 3);
            assert_union_matches_source(&tmp.0, 3, &expected, |id| {
                math.doc_shard(id, routing_by_id[id].as_deref())
            });
        }
    }

    // Double interruption inside finish_or_undo_split itself must recover on the next call.
    for finish_stop in 0..8 {
        let tmp = TempDir::new(&format!("double-crash-{finish_stop}"));
        let (routing_by_id, expected) = make_rich_source(&tmp.0, uuid);
        let mut idx = 0usize;
        let _ = split_shard_files_with_hook(&tmp.0.join("0"), opts, false, &mut |_| {
            let cur = idx;
            idx += 1;
            if cur == marker_rename_idx {
                Err(QuorixError::Io {
                    reason: "crash right after marker rename".to_owned(),
                    caused_by: None,
                })
            } else {
                Ok(())
            }
        });
        let mut f_idx = 0usize;
        let _ = finish_or_undo_split_with_hook(&tmp.0, &mut |_| {
            let cur = f_idx;
            f_idx += 1;
            if cur == finish_stop {
                Err(QuorixError::Io {
                    reason: "second crash during finish".to_owned(),
                    caused_by: None,
                })
            } else {
                Ok(())
            }
        });
        let final_outcome = finish_or_undo_split(&tmp.0).expect("final finish");
        assert!(
            matches!(
                final_outcome,
                SplitRecoveryOutcome::Finished {
                    number_of_shards: 3
                } | SplitRecoveryOutcome::NothingToDo
            ),
            "unexpected final outcome {final_outcome:?}"
        );
        assert_clean_split_layout(&tmp.0, 3);
        assert_union_matches_source(&tmp.0, 3, &expected, |id| {
            math.doc_shard(id, routing_by_id[id].as_deref())
        });
    }
}

#[test]
fn recover_split_dirs_handles_unknown_directories_and_clean_noop() {
    let disk = TempDir::new("recover-dirs");
    let indices = disk.0.join("nodes").join("0").join("indices");
    let clean_dir = indices.join("00000000-0000-0000-0000-000000000001");
    let undo_dir = indices.join("00000000-0000-0000-0000-000000000002");
    let finish_dir = indices.join("00000000-0000-0000-0000-000000000003");
    fs::create_dir_all(clean_dir.join("0")).expect("clean dir");
    fs::create_dir_all(undo_dir.join("0")).expect("undo shard 0");
    fs::create_dir_all(undo_dir.join("1.tmp")).expect("undo tmp");
    fs::create_dir_all(finish_dir.join("0")).expect("finish old shard 0");
    fs::create_dir_all(finish_dir.join("0.tmp")).expect("finish tmp 0");
    fs::create_dir_all(finish_dir.join("1.tmp")).expect("finish tmp 1");
    fs::write(finish_dir.join("1.tmp").join("marker"), b"new-1").expect("tmp 1 marker");
    fs::write(finish_dir.join(SPLIT_COMPLETE_MARKER), b"2\n").expect("split complete");

    let count = recover_split_dirs(std::slice::from_ref(&disk.0)).expect("recover split dirs");
    assert_eq!(count, 2);
    assert!(clean_dir.join("0").is_dir());
    assert!(undo_dir.join("0").is_dir());
    assert!(!undo_dir.join("1.tmp").exists());
    assert!(finish_dir.join("0").is_dir());
    assert!(finish_dir.join("1").join("marker").is_file());
    assert!(!finish_dir.join(SPLIT_COMPLETE_MARKER).exists());

    // Second pass sees no leftovers and does nothing.
    let second = recover_split_dirs(std::slice::from_ref(&disk.0)).expect("second recover");
    assert_eq!(second, 0);
}
