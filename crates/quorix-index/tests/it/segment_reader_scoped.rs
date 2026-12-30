//! Integration tests for the `dyn`-compatible `SegmentReader` trait, strictly scoped
//! `SecurityContext` reader views across every `.qseg` section, `QSRC`/`QNRM`
//! `dwpt::flush` compatibility, and `ArcSwap` point-in-time snapshot pin isolation against
//! concurrent `ShardMergeCoordinator` merges.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks), Miri-compatible.

#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use quorix_common::{
    BitsetView, DlsFilter, FieldId, FieldMaskingRule, FixedBitset, FlsPolicy,
    InternalSystemPrivilege, MaskingAlgorithm, PrimaryTerm, QuorixError, SecurityContext,
    SegmentUlid, SeqNo, ThreadPoolRegistry,
};
use quorix_index::{
    BLOCK_LEN, BkdFieldBuilder, BkdKeyKind, BkdRangeQuery, BkdSectionWriter, CompactionOptions,
    ConcurrencyCheck, DlsBitsetProvider, DocOpType, DocValuesSectionWriter, DocumentId, DwptBuffer,
    DwptDocument, DwptFieldValue, DwptFlushSink, FieldInfoEntry, FieldInfosProto, IdEntry,
    IdPrimaryIndexWriter, Impact, IndexOptions, LiveDocs, MergePoolHandle, NO_MORE_DOCS,
    NormsWriter, PositionOccurrence, PositionsSectionWriter, PostingInput, PostingsSectionWriter,
    QsegFlushSink, QsegReader, QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
    ShardMergeCoordinator, ShardReaderManager, SnapshotSegment, StoredCompressionCodec,
    StoredFieldsConfig, StoredFieldsWriter, TermDictSectionWriter, TermMeta, TieredMergeConfig,
    TieredMergePolicy, byte4_to_int, del_filename, qseg_filename,
};
use quorix_storage::{
    AlignedBufPool, CommitMeta, MmapSlice, OpenFlags, PAGE_SIZE, RandomReadWrite, SegmentFileRef,
    SegmentPinSet, SimStorageIo, StorageIo, SyncMode,
};

#[cfg(miri)]
const MULTI_DOC_COUNT: u32 = 136;
#[cfg(not(miri))]
const MULTI_DOC_COUNT: u32 = 320;

#[cfg(miri)]
const TEST_SF_CODEC: StoredCompressionCodec = StoredCompressionCodec::None;
#[cfg(not(miri))]
const TEST_SF_CODEC: StoredCompressionCodec = StoredCompressionCodec::Lz4;

fn new_rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("tokio current_thread runtime")
}

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

fn seq_no(v: u64) -> SeqNo {
    SeqNo::new(v).expect("valid SeqNo")
}

async fn write_file_bytes(
    io: &SimStorageIo,
    buf_pool: &Arc<AlignedBufPool>,
    path: &Path,
    bytes: &[u8],
) {
    if let Some(parent) = path.parent() {
        io.create_dir_all(parent).expect("create_dir_all");
    }
    let file = io
        .open_buffered(path, OpenFlags::create_truncate())
        .await
        .expect("open buffered for write");
    let mut offset = 0usize;
    while offset < bytes.len() {
        let mut buf = buf_pool.acquire(PAGE_SIZE);
        let take = (bytes.len() - offset).min(buf.cap());
        buf.copy_from_slice(&bytes[offset..offset + take]);
        let sync = if offset + take == bytes.len() {
            SyncMode::Dsync
        } else {
            SyncMode::None
        };
        let (res, returned) = file.write_at(offset as u64, buf, sync).await;
        drop(returned);
        let written = res.expect("write_at succeeds");
        assert_eq!(written, take);
        offset += written;
    }
    drop(file);
}

struct CountingDlsProvider {
    calls: AtomicUsize,
    allowed: Mutex<Option<Arc<FixedBitset>>>,
}

impl CountingDlsProvider {
    fn new(allowed: Option<Arc<FixedBitset>>) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            allowed: Mutex::new(allowed),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn set_allowed(&self, allowed: Option<Arc<FixedBitset>>) {
        *self.allowed.lock().expect("dls allowed mutex") = allowed;
    }
}

impl DlsBitsetProvider for CountingDlsProvider {
    fn dls_bitset(
        &self,
        _segment_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.allowed.lock().expect("dls allowed mutex").clone()
    }
}

fn expected_alpha_occurrences(doc_id: u32) -> Vec<PositionOccurrence> {
    let freq = (doc_id % 3) + 1;
    let base_pos = (doc_id % 7) * 5;
    let base_off = doc_id * 20;
    (0..freq)
        .map(|k| {
            let pos = base_pos + k * 2;
            let start = base_off + k * 6;
            PositionOccurrence::with_offsets(pos, start, start + 5)
        })
        .collect()
}

fn is_del_doc(d: u32) -> bool {
    d == 0 || d == 5 || d == 127 || d == 128 || d == 131
}

fn is_dls_hidden_doc(d: u32) -> bool {
    d == 1 || d == 10 || d == 126 || d == 129 || d == 132
}

struct FullSegmentFixture {
    ulid: SegmentUlid,
    doc_count: u32,
    qseg_bytes: Vec<u8>,
    alpha_meta: TermMeta,
    dense_meta: TermMeta,
    rare_meta: TermMeta,
    hidden_del_meta: TermMeta,
    hidden_dls_meta: TermMeta,
    sources: Vec<Vec<u8>>,
    title_norms: Vec<u8>,
    body_norms: Vec<u8>,
    i64_vals: Vec<i64>,
    u64_vals: Vec<u64>,
    f64_vals: Vec<f64>,
    bool_vals: Vec<bool>,
    single_kw: Vec<String>,
    multi_kw: Vec<Vec<String>>,
    prices: Vec<i64>,
}

fn build_full_segment_fixture(doc_count: u32) -> FullSegmentFixture {
    let ulid = ulid_from_seed(191);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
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
                field_id: 2,
                name: "body".to_owned(),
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
                field_id: 3,
                name: "count".to_owned(),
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
            },
            FieldInfoEntry {
                field_id: 4,
                name: "bytes".to_owned(),
                field_type: "unsigned_long".to_owned(),
                multi_valued: false,
                indexed: false,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 5,
                name: "score".to_owned(),
                field_type: "double".to_owned(),
                multi_valued: false,
                indexed: false,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 6,
                name: "flag".to_owned(),
                field_type: "boolean".to_owned(),
                multi_valued: false,
                indexed: false,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 7,
                name: "category".to_owned(),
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
            },
            FieldInfoEntry {
                field_id: 8,
                name: "tags".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: true,
                indexed: false,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 9,
                name: "price".to_owned(),
                field_type: "long".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();
    let mut dv_writer = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let mut bkd_builder =
        BkdFieldBuilder::with_max_points_in_leaf(FieldId::new(9), BkdKeyKind::I64, 32)
            .expect("bkd builder");
    let mut sf_writer = StoredFieldsWriter::new(
        StoredFieldsConfig::default()
            .with_compression(TEST_SF_CODEC)
            .with_target_block_bytes(256),
    )
    .expect("sf writer");
    let mut norms_writer = NormsWriter::new(doc_count).expect("norms writer");
    let mut id_writer = IdPrimaryIndexWriter::new();

    let mut alpha_postings = Vec::with_capacity(doc_count as usize);
    let mut alpha_occs: Vec<(u32, Vec<PositionOccurrence>)> =
        Vec::with_capacity(doc_count as usize);
    let mut dense_postings = Vec::with_capacity(doc_count as usize);
    let mut rare_postings = Vec::new();
    let mut hidden_del_postings = Vec::new();
    let mut hidden_dls_postings = Vec::new();

    let mut sources = Vec::with_capacity(doc_count as usize);
    let mut title_norms = Vec::with_capacity(doc_count as usize);
    let mut body_norms = Vec::with_capacity(doc_count as usize);
    let mut i64_vals = Vec::with_capacity(doc_count as usize);
    let mut u64_vals = Vec::with_capacity(doc_count as usize);
    let mut f64_vals = Vec::with_capacity(doc_count as usize);
    let mut bool_vals = Vec::with_capacity(doc_count as usize);
    let mut single_kw = Vec::with_capacity(doc_count as usize);
    let mut multi_kw = Vec::with_capacity(doc_count as usize);
    let mut prices = Vec::with_capacity(doc_count as usize);

    for d in 0..doc_count {
        let occs = expected_alpha_occurrences(d);
        let freq = occs.len() as u32;
        alpha_postings.push(PostingInput::new(d, freq, (d % 16) as u8));
        alpha_occs.push((d, occs));
        dense_postings.push(PostingInput::new(d, (d % 2) + 1, (d % 8) as u8));
        if d % 25 == 2 {
            rare_postings.push(PostingInput::new(d, 1, 0));
        }
        if is_del_doc(d) {
            hidden_del_postings.push(PostingInput::new(d, 1, 0));
        }
        if is_dls_hidden_doc(d) {
            hidden_dls_postings.push(PostingInput::new(d, 1, 0));
        }

        let src = format!(r#"{{"doc":{d},"title":"item-{d}"}}"#).into_bytes();
        sf_writer.append_raw_utf8(&src).expect("append source");
        sources.push(src);

        title_norms.push((d % 20 + 1) as u8);
        body_norms.push((d % 30 + 2) as u8);

        i64_vals.push(i64::from(d) * 3 - 50);
        u64_vals.push(u64::from(d) * 7 + 100);
        f64_vals.push(f64::from(d) * 0.5);
        bool_vals.push(d % 2 == 0);

        let cat = if is_dls_hidden_doc(d) {
            "secret_cat".to_owned()
        } else if is_del_doc(d) {
            "deleted_cat".to_owned()
        } else if d % 2 == 0 {
            "public_a".to_owned()
        } else {
            "public_b".to_owned()
        };
        single_kw.push(cat);
        multi_kw.push(vec![
            format!("t{}", d % 3),
            if is_dls_hidden_doc(d) {
                "dls_only_tag".to_owned()
            } else {
                "shared_tag".to_owned()
            },
        ]);

        let price = i64::from(d) * 10;
        bkd_builder.add_i64(d, price).expect("add bkd point");
        prices.push(price);

        id_writer
            .add(
                format!("doc-{d:04}"),
                IdEntry::new(d, 1, seq_no(u64::from(d) + 1), PrimaryTerm::new(1))
                    .expect("id entry"),
            )
            .expect("add id");
    }

    let alpha_pmeta = postings_writer
        .write_term(&alpha_postings, true)
        .expect("write alpha postings");
    let alpha_pos_meta = positions_writer
        .write_term(
            IndexOptions::Offsets,
            alpha_occs.iter().map(|(d, o)| (*d, o.as_slice())),
        )
        .expect("write alpha positions");
    let alpha_meta = TermMeta::from(&alpha_pmeta)
        .with_positions_meta(&alpha_pos_meta)
        .expect("attach alpha positions");

    let dense_pmeta = postings_writer
        .write_term_dense_bitset(&dense_postings, true)
        .expect("write dense postings");
    let dense_meta = TermMeta::from(&dense_pmeta);

    let rare_pmeta = postings_writer
        .write_term(&rare_postings, true)
        .expect("write rare postings");
    let rare_meta = TermMeta::from(&rare_pmeta);

    let hidden_del_pmeta = postings_writer
        .write_term(&hidden_del_postings, true)
        .expect("write hidden_del postings");
    let hidden_del_meta = TermMeta::from(&hidden_del_pmeta);

    let hidden_dls_pmeta = postings_writer
        .write_term(&hidden_dls_postings, true)
        .expect("write hidden_dls postings");
    let hidden_dls_meta = TermMeta::from(&hidden_dls_pmeta);

    // Strictly sorted terms per field!
    td_writer
        .write_field(
            1,
            u64::from(doc_count),
            [
                (b"alpha".as_slice(), alpha_meta),
                (b"hidden_del".as_slice(), hidden_del_meta),
                (b"hidden_dls".as_slice(), hidden_dls_meta),
                (b"rare".as_slice(), rare_meta),
            ],
        )
        .expect("write field 1 term dict");
    td_writer
        .write_field(
            2,
            u64::from(doc_count),
            [(b"dense_common".as_slice(), dense_meta)],
        )
        .expect("write field 2 term dict");

    let (td_bytes, td_summary) = td_writer.finish().expect("td finish");
    qseg.set_field_stats(td_summary.field_bm25_stats());
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, postings_writer.finish())
        .expect("add postings");
    positions_writer
        .finish_into_qseg(&mut qseg)
        .expect("add positions");

    dv_writer
        .add_dense_i64_column(FieldId::new(3), &i64_vals)
        .expect("dv i64");
    dv_writer
        .add_dense_u64_column(FieldId::new(4), &u64_vals)
        .expect("dv u64");
    dv_writer
        .add_dense_f64_column(FieldId::new(5), &f64_vals)
        .expect("dv f64");
    dv_writer
        .add_dense_bool_column(FieldId::new(6), &bool_vals)
        .expect("dv bool");
    dv_writer
        .add_dense_sorted_keyword_column(FieldId::new(7), &single_kw)
        .expect("dv single keyword");
    dv_writer
        .add_sorted_keyword_multi_column(FieldId::new(8), &multi_kw)
        .expect("dv multi keyword");
    let (dv_bytes, _) = dv_writer.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");

    let mut bkd_writer = BkdSectionWriter::new();
    bkd_writer
        .add_field_builder(bkd_builder)
        .expect("add bkd builder");
    qseg.add_section(SectionKind::BkdPoints, bkd_writer.finish().expect("bkd"))
        .expect("add bkd");

    qseg.add_section(SectionKind::StoredFields, sf_writer.finish().expect("sf"))
        .expect("add sf");

    norms_writer
        .add_field(FieldId::new(1), title_norms.clone())
        .expect("norms 1");
    norms_writer
        .add_field(FieldId::new(2), body_norms.clone())
        .expect("norms 2");
    norms_writer.finish_into_qseg(&mut qseg).expect("add norms");

    id_writer.write_to_qseg(&mut qseg).expect("add id index");

    let (qseg_bytes, _) = qseg.into_bytes().expect("serialize qseg");
    FullSegmentFixture {
        ulid,
        doc_count,
        qseg_bytes,
        alpha_meta,
        dense_meta,
        rare_meta,
        hidden_del_meta,
        hidden_dls_meta,
        sources,
        title_norms,
        body_norms,
        i64_vals,
        u64_vals,
        f64_vals,
        bool_vals,
        single_kw,
        multi_kw,
        prices,
    }
}

#[test]
fn segment_reader_trait_object_dyn_compatibility() {
    new_rt().block_on(async {
        let fixture = build_full_segment_fixture(MULTI_DOC_COUNT);
        let io = SimStorageIo::new();
        let buf_pool = AlignedBufPool::with_capacity(8);
        let path = PathBuf::from(format!("/shard/{}", qseg_filename(fixture.ulid)));
        write_file_bytes(&io, &buf_pool, &path, &fixture.qseg_bytes).await;

        let concrete = QsegSegmentReader::open_from_storage(&io, buf_pool, &path, None, None)
            .await
            .expect("open segment");
        let reader: Arc<dyn SegmentReader> = Arc::new(concrete);

        let sec = SecurityContext::unrestricted();
        let priv_tok = InternalSystemPrivilege::acquire_audited_internal("dyn_compat_test");

        assert_eq!(reader.segment_ulid(), fixture.ulid);
        assert_eq!(reader.doc_count_internal(&priv_tok), fixture.doc_count);
        assert_eq!(
            reader.effective_live_docs(&sec).count_ones(),
            fixture.doc_count
        );
        assert!(reader.id_primary_index(&sec).lookup("doc-0000").is_some());
        assert!(reader.term_dict(FieldId::new(1), &sec).is_some());
        assert!(reader.postings(FieldId::new(1), &sec).is_some());
        assert!(reader.positions_offsets(FieldId::new(1), &sec).is_some());
        assert!(reader.postings(FieldId::new(3), &sec).is_none());
        assert!(reader.positions_offsets(FieldId::new(3), &sec).is_none());
        assert!(reader.doc_values(FieldId::new(3), &sec).is_some());
        assert!(reader.bkd_tree(FieldId::new(9), &sec).is_some());
        assert!(reader.vector_index(FieldId::new(1), &sec).is_none());
        assert!(reader.star_tree("default", &sec).is_none());
        assert_eq!(
            reader.norms(FieldId::new(1), &sec),
            Some(fixture.title_norms.as_slice())
        );
        assert_eq!(
            reader.norms(FieldId::new(2), &sec),
            Some(fixture.body_norms.as_slice())
        );
        assert_eq!(
            reader.field_id_by_name("title", &sec),
            Some(FieldId::new(1))
        );
        assert_eq!(
            reader
                .field_info(FieldId::new(1), &sec)
                .expect("field info")
                .name,
            "title"
        );
        assert!(reader.field_bm25_stats(FieldId::new(1), &sec).is_some());

        let fetched = reader
            .fetch_stored_sources(&[0, 5, fixture.doc_count], &sec)
            .await
            .expect("fetch sources");
        assert_eq!(fetched[0], Some(Bytes::from(fixture.sources[0].clone())));
        assert_eq!(fetched[1], Some(Bytes::from(fixture.sources[5].clone())));
        assert_eq!(fetched[2], None);
    });
}

#[test]
fn scoped_multi_section_del_dls_fls_and_masking_exclusions() {
    new_rt().block_on(async {
        let fixture = build_full_segment_fixture(MULTI_DOC_COUNT);
        let io = SimStorageIo::new();
        let buf_pool = AlignedBufPool::with_capacity(8);
        let path = PathBuf::from(format!("/shard/{}", qseg_filename(fixture.ulid)));
        write_file_bytes(&io, &buf_pool, &path, &fixture.qseg_bytes).await;

        let mut dls_bits = FixedBitset::new_all_set(fixture.doc_count);
        for d in 0..fixture.doc_count {
            if is_dls_hidden_doc(d) {
                dls_bits.clear(d);
            }
        }
        let dls_provider = Arc::new(CountingDlsProvider::new(Some(Arc::new(dls_bits))));
        let base_reader = QsegSegmentReader::open_from_storage(
            &io,
            buf_pool,
            &path,
            None,
            Some(Arc::clone(&dls_provider) as Arc<dyn DlsBitsetProvider>),
        )
        .await
        .expect("open segment");

        let unsec = SecurityContext::unrestricted();
        let priv_tok = InternalSystemPrivilege::acquire_audited_internal("scoped_assertions");

        // --- 1) Unrestricted (AllLive) shortcuts ---
        {
            let td = base_reader.term_dict(FieldId::new(1), &unsec).expect("td");
            assert!(td.can_use_min_doc_count_zero());
            assert!(td.stats().is_some());
            assert_eq!(
                td.seek_exact(b"alpha").expect("seek"),
                Some(fixture.alpha_meta)
            );
            assert_eq!(
                td.live_doc_freq(&fixture.alpha_meta).expect("df"),
                fixture.doc_count
            );

            let kw = base_reader.doc_values(FieldId::new(7), &unsec).expect("kw");
            assert_eq!(kw.term_count().expect("tc"), Some(4));

            let bkd = base_reader.bkd_tree(FieldId::new(9), &unsec).expect("bkd");
            assert!(bkd.min_packed().is_some());
            assert!(bkd.max_packed().is_some());
            assert_eq!(
                bkd.point_count_shortcut(),
                Some(u64::from(fixture.doc_count))
            );
            assert_eq!(bkd.doc_count_shortcut(), Some(fixture.doc_count));
            assert!(base_reader.star_tree("st", &unsec).is_none());
        }

        // --- 2) .del tombstones only (via zero-copy with_live_docs) ---
        let mut live_docs = LiveDocs::new_all_live(fixture.ulid, fixture.doc_count).expect("ld");
        for d in 0..fixture.doc_count {
            if is_del_doc(d) {
                live_docs.delete(d).expect("delete");
            }
        }
        let expected_del_live = fixture.doc_count - live_docs.deleted_count();
        let del_reader = base_reader.with_live_docs(Some(Arc::new(live_docs)));
        assert_eq!(del_reader.doc_count_internal(&priv_tok), fixture.doc_count);
        assert_eq!(
            del_reader.effective_live_docs(&unsec).count_ones(),
            expected_del_live
        );

        // Verify `_id` excludes tombstones.
        let id_view = del_reader.id_primary_index(&unsec);
        assert!(id_view.lookup("doc-0000").is_none());
        assert!(id_view.lookup("doc-0005").is_none());
        assert!(id_view.lookup("doc-0002").is_some());
        assert_eq!(
            id_view
                .iter()
                .collect::<Result<Vec<_>, _>>()
                .expect("iter")
                .len(),
            expected_del_live as usize
        );

        // Verify `term_dict` hides `hidden_del` everywhere.
        let td_del = del_reader.term_dict(FieldId::new(1), &unsec).expect("td");
        assert_eq!(td_del.seek_exact(b"hidden_del").expect("seek"), None);
        assert_eq!(
            td_del
                .seek_ceil(b"hidden_del")
                .expect("seek_ceil")
                .expect("next term")
                .0,
            b"hidden_dls"
        );
        let terms_del: Vec<Vec<u8>> = td_del.iter_all().map(|r| r.expect("term").0).collect();
        assert_eq!(
            terms_del,
            vec![b"alpha".to_vec(), b"hidden_dls".to_vec(), b"rare".to_vec()]
        );
        assert_eq!(
            td_del.live_doc_freq(&fixture.alpha_meta).expect("df"),
            expected_del_live
        );

        // Verify `postings` (SIMD_BP128 + DENSE_BITSET).
        let p_alpha = del_reader
            .postings(FieldId::new(1), &unsec)
            .expect("postings 1");
        let mut c_alpha = p_alpha
            .open_cursor_from_term_meta(&fixture.alpha_meta)
            .expect("alpha cursor");
        let mut seen_alpha = Vec::new();
        while c_alpha.next_doc() != NO_MORE_DOCS {
            seen_alpha.push((c_alpha.doc(), c_alpha.freq()));
        }
        let exp_alpha: Vec<(u32, u32)> = (0..fixture.doc_count)
            .filter(|&d| !is_del_doc(d))
            .map(|d| (d, (d % 3) + 1))
            .collect();
        assert_eq!(seen_alpha, exp_alpha);

        let mut c_blk = p_alpha
            .open_cursor_from_term_meta(&fixture.alpha_meta)
            .expect("alpha bulk cursor");
        let mut bulk_docs = Vec::new();
        let mut dbuf = [0u32; BLOCK_LEN];
        let mut tbuf = [0u32; BLOCK_LEN];
        loop {
            let n = c_blk.decode_live_block(&mut dbuf, &mut tbuf);
            if n == 0 {
                break;
            }
            bulk_docs.extend_from_slice(&dbuf[..n]);
        }
        assert_eq!(
            bulk_docs,
            exp_alpha.iter().map(|&(d, _)| d).collect::<Vec<_>>()
        );

        let p_dense = del_reader
            .postings(FieldId::new(2), &unsec)
            .expect("postings 2");
        let mut c_dense = p_dense
            .open_cursor_from_term_meta(&fixture.dense_meta)
            .expect("dense cursor");
        let mut seen_dense = Vec::new();
        while c_dense.next_doc() != NO_MORE_DOCS {
            seen_dense.push(c_dense.doc());
        }
        assert_eq!(seen_dense, bulk_docs);

        // Bulk bitset construction equals draining the cursors, for both container modes and
        // under tombstones/DLS.
        let bits_of = |docs: &[u32]| {
            let mut bs = FixedBitset::new_empty(fixture.doc_count);
            for &d in docs {
                bs.set(d);
            }
            bs
        };
        assert_eq!(
            p_alpha
                .term_bitset(fixture.alpha_meta.to_term_posting_meta(), fixture.doc_count)
                .expect("alpha term bitset"),
            bits_of(&bulk_docs)
        );
        assert_eq!(
            p_dense
                .term_bitset(fixture.dense_meta.to_term_posting_meta(), fixture.doc_count)
                .expect("dense term bitset"),
            bits_of(&seen_dense)
        );

        let mut win_mask = [u64::MAX; 16];
        let win_cnt = p_dense
            .intersect_dense_window_1024(
                fixture.dense_meta.to_term_posting_meta(),
                0,
                &mut win_mask,
            )
            .expect("dense window intersect");
        assert_eq!(win_cnt, expected_del_live);
        assert_eq!(win_mask[0] & 1, 0); // doc 0 deleted

        // The cursor-level presence intersection equals the reader-level one, whatever the
        // cursor position, and is `None` for packed postings.
        let mut cursor_mask = [u64::MAX; 16];
        assert_eq!(
            c_dense.intersect_dense_window_1024(0, &mut cursor_mask),
            Some(win_cnt)
        );
        assert_eq!(cursor_mask, win_mask);
        let mut alpha_mask = [u64::MAX; 16];
        let alpha_cursor = p_alpha
            .open_cursor_from_term_meta(&fixture.alpha_meta)
            .expect("alpha cursor");
        assert_eq!(
            alpha_cursor.intersect_dense_window_1024(0, &mut alpha_mask),
            None
        );
        assert_eq!(alpha_mask, [u64::MAX; 16]);

        let all_mask = [u64::MAX; 16];
        let mut tf_out_mask = [0u64; 16];
        let mut tf_out = [0u32; 1024];
        let tf_cnt = p_dense
            .extract_dense_window_tfs_1024(
                fixture.dense_meta.to_term_posting_meta(),
                0,
                &all_mask,
                &mut tf_out_mask,
                &mut tf_out,
            )
            .expect("dense window tfs");
        assert_eq!(tf_cnt, expected_del_live);
        assert_eq!(tf_out_mask[0] & (1 << 5), 0); // doc 5 deleted
        assert_eq!(tf_out[2], 1);
        assert_eq!(tf_out[3], 2);

        // Verify `positions_offsets` lockstep skipping across tombstones and variable tf!
        let pos_view = del_reader
            .positions_offsets(FieldId::new(1), &unsec)
            .expect("positions");
        let mut pos_reader = pos_view
            .open_term(&fixture.alpha_meta)
            .expect("open alpha positions");
        let mut occs = Vec::new();
        assert!(
            !pos_reader
                .read_doc_occurrences(0, &mut occs)
                .expect("doc 0")
        );
        assert!(occs.is_empty());
        assert!(
            pos_reader
                .read_doc_occurrences(2, &mut occs)
                .expect("doc 2")
        );
        assert_eq!(occs, expected_alpha_occurrences(2));
        assert!(
            !pos_reader
                .read_doc_occurrences(5, &mut occs)
                .expect("doc 5")
        );
        assert!(
            pos_reader
                .read_doc_occurrences(126, &mut occs)
                .expect("doc 126")
        );
        assert_eq!(occs, expected_alpha_occurrences(126));
        assert!(
            !pos_reader
                .read_doc_occurrences(127, &mut occs)
                .expect("doc 127")
        );
        assert!(
            !pos_reader
                .read_doc_occurrences(128, &mut occs)
                .expect("doc 128")
        );
        assert!(
            pos_reader
                .read_doc_occurrences(129, &mut occs)
                .expect("doc 129")
        );
        assert_eq!(occs, expected_alpha_occurrences(129));
        assert!(
            pos_reader
                .read_doc_occurrences(135, &mut occs)
                .expect("doc 135")
        );
        assert_eq!(occs, expected_alpha_occurrences(135));

        // --- 3) .del + DLS Intersected (including caching & fail-closed checks) ---
        let cacheable_dls = DlsFilter::Predicate {
            expr_hash: 0xABCD_1234,
            raw_query_json: r#"{"term":{"public":true}}"#.to_owned(),
            has_user_substitution: false,
        };
        let dls_sec = SecurityContext::unrestricted()
            .with_epoch(1)
            .with_dls(cacheable_dls.clone());

        dls_provider.calls.store(0, Ordering::SeqCst);
        let eff1 = del_reader.effective_live_docs(&dls_sec);
        let eff2 = del_reader.effective_live_docs(&dls_sec);
        assert_eq!(dls_provider.call_count(), 1, "cacheable DLS must hit cache");
        let expected_both: Vec<u32> = (0..fixture.doc_count)
            .filter(|&d| !is_del_doc(d) && !is_dls_hidden_doc(d))
            .collect();
        assert_eq!(eff1.count_ones(), expected_both.len() as u32);
        assert_eq!(eff2.count_ones(), expected_both.len() as u32);

        // Changing security_epoch invalidates cache key.
        let dls_epoch2 = SecurityContext::unrestricted()
            .with_epoch(2)
            .with_dls(cacheable_dls);
        let _ = del_reader.effective_live_docs(&dls_epoch2);
        assert_eq!(
            dls_provider.call_count(),
            2,
            "new security_epoch must miss cache"
        );

        // Uncacheable ${user.*} DLS MUST bypass cache on every call.
        let user_dls_sec =
            SecurityContext::unrestricted()
                .with_epoch(2)
                .with_dls(DlsFilter::Predicate {
                    expr_hash: 0x9999,
                    raw_query_json: r#"{"term":{"owner":"${user.name}"}}"#.to_owned(),
                    has_user_substitution: true,
                });
        let before_user = dls_provider.call_count();
        let _ = del_reader.effective_live_docs(&user_dls_sec);
        let _ = del_reader.effective_live_docs(&user_dls_sec);
        assert_eq!(
            dls_provider.call_count(),
            before_user + 2,
            "user-substitution DLS must bypass cache"
        );

        // Strict-DLS IDF disables field_bm25_stats.
        let strict_dls_sec = dls_sec.clone().with_strict_dls_idf(true);
        assert!(
            del_reader
                .field_bm25_stats(FieldId::new(1), &dls_sec)
                .is_some()
        );
        assert!(
            del_reader
                .field_bm25_stats(FieldId::new(1), &strict_dls_sec)
                .is_none()
        );

        // Term dict under .del + DLS hides both hidden_del and hidden_dls and stats.
        let td_dls = del_reader
            .term_dict(FieldId::new(1), &dls_sec)
            .expect("td dls");
        assert!(!td_dls.can_use_min_doc_count_zero());
        assert!(td_dls.stats().is_none());
        assert_eq!(td_dls.seek_exact(b"hidden_del").expect("seek"), None);
        assert_eq!(td_dls.seek_exact(b"hidden_dls").expect("seek"), None);
        let prefix_terms: Vec<Vec<u8>> = td_dls
            .prefix_iter(b"hidden_")
            .map(|r| r.expect("prefix").0)
            .collect();
        assert!(prefix_terms.is_empty());
        assert_eq!(
            td_dls.live_doc_freq(&fixture.alpha_meta).expect("df"),
            expected_both.len() as u32
        );

        // Check `hidden_dls_meta` and `hidden_del_meta` directly yield zero postings.
        let p_dls = del_reader
            .postings(FieldId::new(1), &dls_sec)
            .expect("postings");
        assert_eq!(
            p_dls
                .open_cursor_from_term_meta(&fixture.hidden_dls_meta)
                .expect("cur")
                .next_doc(),
            NO_MORE_DOCS
        );
        assert_eq!(
            p_dls
                .open_cursor_from_term_meta(&fixture.hidden_del_meta)
                .expect("cur")
                .next_doc(),
            NO_MORE_DOCS
        );
        assert_eq!(
            p_dls
                .open_cursor_from_term_meta(&fixture.rare_meta)
                .expect("cur")
                .advance(0),
            2
        );

        // Check `positions_offsets` under .del + DLS.
        let pos_dls = del_reader
            .positions_offsets(FieldId::new(1), &dls_sec)
            .expect("pos dls");
        let mut pr_dls = pos_dls.open_term(&fixture.alpha_meta).expect("open");
        assert_eq!(pr_dls.next_doc().expect("first live"), 2);
        assert_eq!(pr_dls.advance(126).expect("skip hidden"), 130);
        let mut got_occs = Vec::new();
        pr_dls
            .collect_current_doc_occurrences(&mut got_occs)
            .expect("collect");
        assert_eq!(got_occs, expected_alpha_occurrences(130));

        // Check numeric Doc Values (i64, u64, f64, bool).
        let dv_i64 = del_reader
            .doc_values(FieldId::new(3), &dls_sec)
            .expect("dv 3");
        assert!(dv_i64.is_numeric());
        assert_eq!(dv_i64.iter_doc_values_i64(0).expect("i64 del").count(), 0);
        assert_eq!(dv_i64.iter_doc_values_i64(1).expect("i64 dls").count(), 0);
        assert_eq!(
            dv_i64
                .iter_doc_values_i64(2)
                .expect("i64 live")
                .collect::<Vec<_>>(),
            vec![fixture.i64_vals[2]]
        );
        let mut pres = [0u64; 16];
        let mut vals_i64 = [0i64; 1024];
        let cnt_i64 = dv_i64
            .extract_batch_1024_i64(0, &all_mask, &mut pres, &mut vals_i64)
            .expect("extract i64");
        assert_eq!(cnt_i64, expected_both.len() as u32);
        let mut range_mask = [0u64; 16];
        let rcnt = dv_i64
            .eval_range_1024_i64(0, &all_mask, None, None, true, true, &mut range_mask)
            .expect("range i64");
        assert_eq!(rcnt, expected_both.len() as u32);

        let dv_u64 = del_reader
            .doc_values(FieldId::new(4), &dls_sec)
            .expect("dv 4");
        assert_eq!(dv_u64.iter_doc_values_u64(1).expect("u64 dls").count(), 0);
        assert_eq!(
            dv_u64
                .iter_doc_values_u64(2)
                .expect("u64 live")
                .collect::<Vec<_>>(),
            vec![fixture.u64_vals[2]]
        );
        let dv_f64 = del_reader
            .doc_values(FieldId::new(5), &dls_sec)
            .expect("dv 5");
        assert_eq!(dv_f64.iter_doc_values_f64(0).expect("f64 del").count(), 0);
        assert_eq!(
            dv_f64
                .iter_doc_values_f64(2)
                .expect("f64 live")
                .collect::<Vec<_>>(),
            vec![fixture.f64_vals[2]]
        );
        let dv_bool = del_reader
            .doc_values(FieldId::new(6), &dls_sec)
            .expect("dv 6");
        assert_eq!(
            dv_bool.iter_doc_values_bool(0).expect("bool del").count(),
            0
        );
        assert_eq!(
            dv_bool
                .iter_doc_values_bool(2)
                .expect("bool live")
                .collect::<Vec<_>>(),
            vec![fixture.bool_vals[2]]
        );

        // Check single-valued & multi-valued sorted keyword Doc Values.
        let dv_kw = del_reader
            .doc_values(FieldId::new(7), &dls_sec)
            .expect("dv 7");
        assert!(dv_kw.is_sorted_keyword());
        assert_eq!(dv_kw.term_count().expect("tc hidden"), None);
        assert_eq!(
            dv_kw.lookup_term(b"secret_cat").expect("secret hidden"),
            None
        );
        assert_eq!(
            dv_kw.lookup_term(b"deleted_cat").expect("deleted hidden"),
            None
        );
        assert!(
            dv_kw
                .lookup_term(b"public_a")
                .expect("public visible")
                .is_some()
        );
        let mut ord_buf = Vec::new();
        dv_kw.doc_ordinals(1, &mut ord_buf).expect("dls ords");
        assert!(ord_buf.is_empty());
        assert!(dv_kw.doc_terms(0).expect("del terms").is_empty());
        assert_eq!(
            dv_kw.doc_terms(2).expect("live terms"),
            vec![fixture.single_kw[2].as_bytes().to_vec()]
        );
        let mut seen_kw_docs = Vec::new();
        dv_kw
            .for_each_batch_1024_ordinals(0, &all_mask, |d, _ord| seen_kw_docs.push(d))
            .expect("for_each kw");
        assert_eq!(seen_kw_docs, expected_both);

        let dv_mkw = del_reader
            .doc_values(FieldId::new(8), &dls_sec)
            .expect("dv 8");
        assert!(dv_mkw.is_multi_valued());
        assert_eq!(
            dv_mkw.lookup_term(b"dls_only_tag").expect("hidden tag"),
            None
        );
        assert!(
            dv_mkw
                .lookup_term(b"shared_tag")
                .expect("shared tag")
                .is_some()
        );
        assert!(dv_mkw.doc_terms(1).expect("dls multi").is_empty());
        let mut expected_multi: Vec<Vec<u8>> = fixture.multi_kw[2]
            .iter()
            .map(|s| s.as_bytes().to_vec())
            .collect();
        expected_multi.sort();
        expected_multi.dedup();
        assert_eq!(dv_mkw.doc_terms(2).expect("live multi"), expected_multi);

        // Check BKD reader under .del + DLS.
        let bkd_dls = del_reader.bkd_tree(FieldId::new(9), &dls_sec).expect("bkd");
        assert!(bkd_dls.min_packed().is_none());
        assert!(bkd_dls.max_packed().is_none());
        assert!(bkd_dls.point_count_shortcut().is_none());
        assert!(bkd_dls.doc_count_shortcut().is_none());
        let all_bkd = BkdRangeQuery::all();
        let mut bkd_bits = FixedBitset::new_empty(fixture.doc_count);
        let bkd_stats = bkd_dls
            .intersect_range_bitset(&all_bkd, &mut bkd_bits)
            .expect("bkd bitset");
        assert_eq!(bkd_stats.docs_matched, expected_both.len() as u64);
        assert!(!bkd_bits.contains(0));
        assert!(!bkd_bits.contains(1));
        assert!(bkd_bits.contains(2));
        let lo_price = fixture.prices[0];
        let hi_price = fixture.prices[10];
        let sub_q = BkdRangeQuery::from_i64(Bound::Included(lo_price), Bound::Included(hi_price));
        let expected_sub = (0u32..=10)
            .filter(|&d| !is_del_doc(d) && !is_dls_hidden_doc(d))
            .count() as u64;
        assert_eq!(
            bkd_dls.count_range(&sub_q).expect("bkd count"),
            expected_sub
        );
        let mut bkd_win = [0u64; 16];
        let wstats = bkd_dls
            .intersect_range_window_1024(&sub_q, 0, &mut bkd_win)
            .expect("bkd win");
        assert_eq!(wstats.docs_matched, expected_sub);

        // Check stored `_source` under .del + DLS.
        let fetched = del_reader
            .fetch_stored_sources(&[0, 1, 2, 5, 10, 130], &dls_sec)
            .await
            .expect("fetch dls");
        assert_eq!(fetched[0], None); // .del
        assert_eq!(fetched[1], None); // DLS
        assert_eq!(fetched[2], Some(Bytes::from(fixture.sources[2].clone())));
        assert_eq!(fetched[3], None); // .del
        assert_eq!(fetched[4], None); // DLS
        assert_eq!(fetched[5], Some(Bytes::from(fixture.sources[130].clone())));

        // Fail-closed DLS: missing provider OR provider returning None exposes zero docs.
        let no_provider = del_reader.with_dls_provider(None);
        assert_eq!(no_provider.effective_live_docs(&dls_sec).count_ones(), 0);
        assert!(
            no_provider
                .id_primary_index(&dls_sec)
                .lookup("doc-0002")
                .is_none()
        );
        assert_eq!(
            no_provider
                .bkd_tree(FieldId::new(9), &dls_sec)
                .expect("bkd")
                .count_range(&all_bkd)
                .expect("cnt"),
            0
        );
        assert_eq!(
            no_provider
                .fetch_stored_sources(&[2], &dls_sec)
                .await
                .expect("fetch"),
            vec![None]
        );

        dls_provider.set_allowed(None);
        let none_dls_sec =
            SecurityContext::unrestricted()
                .with_epoch(99)
                .with_dls(DlsFilter::Predicate {
                    expr_hash: 0xDEAD,
                    raw_query_json: r#"{"match_none":{}}"#.to_owned(),
                    has_user_substitution: false,
                });
        assert_eq!(
            del_reader.effective_live_docs(&none_dls_sec).count_ones(),
            0
        );
        assert!(
            del_reader
                .id_primary_index(&none_dls_sec)
                .lookup("doc-0002")
                .is_none()
        );

        // --- 4) FLS Include / Exclude & Masking ---
        let fls_inc = SecurityContext::unrestricted().with_fls(FlsPolicy::Include(vec![
            "title".to_owned(),
            "price".to_owned(),
        ]));
        assert!(del_reader.term_dict(FieldId::new(1), &fls_inc).is_some());
        assert!(del_reader.postings(FieldId::new(1), &fls_inc).is_some());
        assert!(
            del_reader
                .positions_offsets(FieldId::new(1), &fls_inc)
                .is_some()
        );
        assert!(del_reader.norms(FieldId::new(1), &fls_inc).is_some());
        assert!(del_reader.bkd_tree(FieldId::new(9), &fls_inc).is_some());
        assert!(del_reader.term_dict(FieldId::new(2), &fls_inc).is_none());
        assert!(del_reader.postings(FieldId::new(2), &fls_inc).is_none());
        assert!(
            del_reader
                .positions_offsets(FieldId::new(2), &fls_inc)
                .is_none()
        );
        assert!(del_reader.norms(FieldId::new(2), &fls_inc).is_none());
        assert!(del_reader.doc_values(FieldId::new(3), &fls_inc).is_none());
        assert!(del_reader.doc_values(FieldId::new(7), &fls_inc).is_none());
        assert!(del_reader.field_id_by_name("title", &fls_inc).is_some());
        assert!(del_reader.field_id_by_name("body", &fls_inc).is_none());
        assert!(del_reader.field_info(FieldId::new(2), &fls_inc).is_none());
        assert!(
            del_reader
                .field_bm25_stats(FieldId::new(2), &fls_inc)
                .is_none()
        );
        assert!(del_reader.star_tree("st", &fls_inc).is_none());
        assert!(matches!(
            del_reader.fetch_stored_sources(&[2], &fls_inc).await,
            Err(QuorixError::Forbidden { .. })
        ));

        let fls_exc = SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec![
            "body".to_owned(),
            "category".to_owned(),
        ]));
        assert!(del_reader.term_dict(FieldId::new(1), &fls_exc).is_some());
        assert!(del_reader.norms(FieldId::new(2), &fls_exc).is_none());
        assert!(del_reader.doc_values(FieldId::new(7), &fls_exc).is_none());
        assert!(matches!(
            del_reader.fetch_stored_sources(&[2], &fls_exc).await,
            Err(QuorixError::Forbidden { .. })
        ));

        let masked = SecurityContext::unrestricted()
            .with_masking_rule(FieldMaskingRule::new("title", MaskingAlgorithm::Redact));
        assert!(del_reader.star_tree("st", &masked).is_none());
        assert!(matches!(
            del_reader.fetch_stored_sources(&[2], &masked).await,
            Err(QuorixError::Forbidden { .. })
        ));
    });
}

#[test]
fn scoped_dwpt_qsrc_and_16b_qnrm_compatibility() {
    new_rt().block_on(async {
        let ulid = ulid_from_seed(202);
        let mut dwpt = DwptBuffer::new(ulid);
        let docs = [
            (
                "d0",
                "alpha beta",
                10i64,
                br#"{"id":"d0","v":1}"#.as_slice(),
            ),
            (
                "d1",
                "alpha beta gamma",
                20i64,
                br#"{"id":"d1","v":2}"#.as_slice(),
            ),
            ("d2", "alpha", 30i64, br#"{"id":"d2","v":3}"#.as_slice()),
        ];
        for (i, (id, text, num, raw)) in docs.iter().enumerate() {
            let fields = [
                (FieldId::new(0), "msg", DwptFieldValue::Text(text)),
                (FieldId::new(1), "n", DwptFieldValue::Long(*num)),
            ];
            dwpt.index_document(
                &DwptDocument {
                    id: DocumentId::user_provided(*id).expect("id"),
                    op_type: DocOpType::Index,
                    concurrency: ConcurrencyCheck::None,
                    primary_term: PrimaryTerm::INITIAL,
                    fields: &fields,
                    raw_source: raw,
                },
                seq_no(i as u64 + 1),
                i as u64 + 1,
            )
            .expect("index doc");
        }

        let sink = QsegFlushSink::in_memory();
        sink.flush_dwpt(&dwpt).expect("flush dwpt");
        let qseg = Arc::new(
            sink.open_reader(ulid)
                .expect("open")
                .expect("segment present"),
        );

        let mut dls = FixedBitset::new_all_set(3);
        dls.clear(2);
        let provider = Arc::new(CountingDlsProvider::new(Some(Arc::new(dls))));
        let reader =
            QsegSegmentReader::from_qseg(qseg, None, Some(provider as Arc<dyn DlsBitsetProvider>))
                .expect("from_qseg dwpt");

        let unsec = SecurityContext::unrestricted();
        let norms = reader
            .norms(FieldId::new(0), &unsec)
            .expect("16B QNRM norms");
        assert_eq!(norms.len(), 3);
        assert_eq!(byte4_to_int(norms[0]), 2);
        assert_eq!(byte4_to_int(norms[1]), 3);
        assert_eq!(byte4_to_int(norms[2]), 1);

        let mut ld = LiveDocs::new_all_live(ulid, 3).expect("ld");
        ld.delete(0).expect("delete 0");
        let del_reader = reader.with_live_docs(Some(Arc::new(ld)));
        let dls_sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
            expr_hash: 77,
            raw_query_json: r#"{"term":{"keep":true}}"#.to_owned(),
            has_user_substitution: false,
        });

        let fetched = del_reader
            .fetch_stored_sources(&[0, 1, 2], &dls_sec)
            .await
            .expect("fetch qsrc");
        assert_eq!(fetched[0], None); // .del
        assert_eq!(
            fetched[1],
            Some(Bytes::from_static(br#"{"id":"d1","v":2}"#))
        );
        assert_eq!(fetched[2], None); // DLS

        let fls_sec =
            SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["msg".to_owned()]));
        assert!(del_reader.norms(FieldId::new(0), &fls_sec).is_none());
        assert!(matches!(
            del_reader.fetch_stored_sources(&[1], &fls_sec).await,
            Err(QuorixError::Forbidden { .. })
        ));

        // Verify Zstd QSTF via buffered non-mmap storage reader outside Miri.
        #[cfg(not(miri))]
        {
            let z_ulid = ulid_from_seed(203);
            let mut z_qseg = QsegWriter::new(z_ulid, 2).expect("z_qseg");
            let mut z_sf = StoredFieldsWriter::new(
                StoredFieldsConfig::default()
                    .with_compression(StoredCompressionCodec::Zstd)
                    .with_target_block_bytes(256),
            )
            .expect("z_sf");
            z_sf.append_raw_utf8(br#"{"z":0}"#).expect("append 0");
            z_sf.append_raw_utf8(br#"{"z":1}"#).expect("append 1");
            z_qseg
                .add_section(
                    SectionKind::StoredFields,
                    z_sf.finish().expect("finish z_sf"),
                )
                .expect("add z_sf");
            let (z_bytes, _) = z_qseg.into_bytes().expect("serialize z_qseg");
            let io = SimStorageIo::new();
            let pool = AlignedBufPool::with_capacity(4);
            let path = PathBuf::from(format!("/shard/{}", qseg_filename(z_ulid)));
            write_file_bytes(&io, &pool, &path, &z_bytes).await;
            let z_reader = QsegSegmentReader::open_from_storage(&io, pool, &path, None, None)
                .await
                .expect("open zstd");
            let z_out = z_reader
                .fetch_stored_sources(&[0, 1], &unsec)
                .await
                .expect("fetch zstd");
            assert_eq!(z_out[0], Some(Bytes::from_static(br#"{"z":0}"#)));
            assert_eq!(z_out[1], Some(Bytes::from_static(br#"{"z":1}"#)));
        }
    });
}

fn build_mergeable_qseg(
    ulid: SegmentUlid,
    prefix: &str,
    doc_count: u32,
) -> (Vec<u8>, SegmentFileRef) {
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg");
    let mut td = TermDictSectionWriter::new();
    let mut postings = PostingsSectionWriter::new();
    let mut sf = StoredFieldsWriter::new(
        StoredFieldsConfig::default()
            .with_compression(TEST_SF_CODEC)
            .with_target_block_bytes(256),
    )
    .expect("sf");
    let mut id_writer = IdPrimaryIndexWriter::new();

    let mut all_postings = Vec::with_capacity(doc_count as usize);
    for d in 0..doc_count {
        let id = format!("{prefix}-{d:03}");
        let src = format!(r#"{{"id":"{id}","seg":"{prefix}"}}"#);
        sf.append_raw_utf8(src.as_bytes()).expect("append src");
        all_postings.push(PostingInput::new(d, 1, 0));
        id_writer
            .add(
                id,
                IdEntry::new(d, 1, seq_no(u64::from(d) + 1), PrimaryTerm::new(1))
                    .expect("id entry"),
            )
            .expect("add id");
    }

    if doc_count > 0 {
        let pmeta = postings.write_term(&all_postings, true).expect("postings");
        td.write_field(
            1,
            u64::from(doc_count),
            std::iter::once((prefix.as_bytes(), TermMeta::from(&pmeta))),
        )
        .expect("td");
        qseg.add_section(SectionKind::TermDictFst, td.finish().expect("td").0)
            .expect("add td");
        qseg.add_section(SectionKind::Postings, postings.finish())
            .expect("add postings");
    }
    qseg.add_section(SectionKind::StoredFields, sf.finish().expect("sf"))
        .expect("add sf");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 1,
            name: "tag".to_owned(),
            field_type: "keyword".to_owned(),
            multi_valued: false,
            indexed: true,
            doc_values: false,
            stored: true,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        }],
    })
    .expect("field infos");
    id_writer.write_to_qseg(&mut qseg).expect("id index");

    let (bytes, summary) = qseg.into_bytes().expect("into_bytes");
    let mut file_ref = summary
        .to_segment_file_ref_with_live_docs(doc_count)
        .expect("file_ref");
    file_ref.qseg_filename = qseg_filename(ulid);
    (bytes, file_ref)
}

#[test]
fn snapshot_manager_concurrent_nrt_refresh_and_merge_pin_isolation() {
    let io = Arc::new(SimStorageIo::new());
    let buf_pool = AlignedBufPool::with_capacity(16);
    let shard_dir = PathBuf::from("/shard/0");
    let shard_uuid = [0xAB; 16];

    #[cfg(miri)]
    let docs_per_seg = 2u32;
    #[cfg(not(miri))]
    let docs_per_seg = 16u32;

    #[cfg(miri)]
    let merge_threads = 1usize;
    #[cfg(not(miri))]
    let merge_threads = 2usize;

    let mut tp_cfg = quorix_common::ThreadPoolRegistryConfig::default();
    tp_cfg.merge.threads = merge_threads;
    let registry = Arc::new(ThreadPoolRegistry::new(tp_cfg).expect("pool registry"));
    let merge_pool = MergePoolHandle::from_registry(Arc::clone(&registry));

    let u1 = ulid_from_seed(301);
    let u2 = ulid_from_seed(302);
    let u3 = ulid_from_seed(303);
    let u4 = ulid_from_seed(304);
    let u12 = ulid_from_seed(312);
    let u34 = ulid_from_seed(334);
    let u_all = ulid_from_seed(399);

    let rt = new_rt();
    let (coordinator, manager, initial_del_name) = rt.block_on(async {
        let mut refs = Vec::new();
        for (ulid, prefix) in [(u1, "s1"), (u2, "s2"), (u3, "s3"), (u4, "s4")] {
            let (bytes, file_ref) = build_mergeable_qseg(ulid, prefix, docs_per_seg);
            write_file_bytes(
                io.as_ref(),
                &buf_pool,
                &shard_dir.join(&file_ref.qseg_filename),
                &bytes,
            )
            .await;
            refs.push(file_ref);
        }

        let initial_meta = CommitMeta::new(
            1,
            shard_uuid,
            PrimaryTerm::new(1),
            seq_no(40),
            seq_no(40),
            0,
            refs,
        );
        let coordinator = ShardMergeCoordinator::from_commit_meta(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            shard_dir.clone(),
            initial_meta,
            merge_pool,
            TieredMergePolicy::new(TieredMergeConfig::default()).expect("policy"),
            CompactionOptions {
                stored_fields_config: StoredFieldsConfig::default().with_compression(TEST_SF_CODEC),
                ..CompactionOptions::default()
            },
        )
        .await
        .expect("coordinator");

        let manager = Arc::new(ShardReaderManager::new_empty());
        let g1 = manager
            .refresh_from_coordinator(
                &coordinator,
                io.as_ref(),
                Arc::clone(&buf_pool),
                &shard_dir,
                None,
            )
            .await
            .expect("initial refresh");
        assert_eq!(g1, 1);

        // Sanity check unused SnapshotSegment::from_qseg_reader helper.
        let sample_reader = QsegSegmentReader::open_from_storage(
            io.as_ref(),
            Arc::clone(&buf_pool),
            &shard_dir.join(qseg_filename(u1)),
            None,
            None,
        )
        .await
        .expect("open sample");
        let _ = SnapshotSegment::from_qseg_reader(sample_reader);
        assert_eq!(
            del_filename(u1, 1),
            SnapshotSegment::new(manager.acquire_snapshot().segment(u1).expect("u1").clone())
                .with_del_filename(del_filename(u1, 1))
                .del_filename()
                .expect("del filename")
        );

        (coordinator, manager, del_filename(u1, 1))
    });

    // Hold old_guard pinning all 4 initial segments across NRT deletes and merges.
    let old_guard = manager.acquire_snapshot();
    assert_eq!(old_guard.len(), 4);
    let pin_set = manager.pin_set();
    let f1 = qseg_filename(u1);
    let f2 = qseg_filename(u2);
    let f3 = qseg_filename(u3);
    let f4 = qseg_filename(u4);
    assert!(pin_set.is_pinned(&f1));
    assert!(pin_set.is_pinned(&f2));
    assert!(pin_set.is_pinned(&f3));
    assert!(pin_set.is_pinned(&f4));

    // Apply NRT delete on doc 0 of u1, commit del (commit_gen = 2), and refresh manager.
    let _ = coordinator.apply_delete(u1, 0).expect("delete u1 doc 0");
    let _ = rt.block_on(async {
        coordinator
            .flush_pending_deletes(None, &pin_set)
            .await
            .expect("flush del")
    });
    let _ = rt.block_on(async {
        manager
            .refresh_from_coordinator(
                &coordinator,
                io.as_ref(),
                Arc::clone(&buf_pool),
                &shard_dir,
                None,
            )
            .await
            .expect("nrt refresh")
    });
    let post_del_guard = manager.acquire_snapshot();
    let sec = SecurityContext::unrestricted();
    assert!(
        old_guard
            .segment(u1)
            .expect("old u1")
            .id_primary_index(&sec)
            .lookup("s1-000")
            .is_some()
    );
    assert!(
        post_del_guard
            .segment(u1)
            .expect("new u1")
            .id_primary_index(&sec)
            .lookup("s1-000")
            .is_none()
    );
    assert!(pin_set.is_pinned(&initial_del_name));
    drop(post_del_guard);

    // Spawn background reader continuously acquiring snapshots and querying docs during merges.
    let stop_reader = Arc::new(AtomicBool::new(false));
    let reader_ok_iters = Arc::new(AtomicUsize::new(0));
    let reader_handle = {
        let manager = Arc::clone(&manager);
        let stop_reader = Arc::clone(&stop_reader);
        let reader_ok_iters = Arc::clone(&reader_ok_iters);
        std::thread::spawn(move || {
            let reader_rt = new_rt();
            let reader_sec = SecurityContext::unrestricted();
            reader_rt.block_on(async move {
                // At least one pass runs even when the merges end before this thread starts.
                loop {
                    let snap = manager.acquire_snapshot();
                    let mut live_s2 = 0usize;
                    for seg in snap.readers() {
                        if let Some(entry) = seg.id_primary_index(&reader_sec).lookup("s2-000") {
                            let srcs = seg
                                .fetch_stored_sources(&[entry.doc_id], &reader_sec)
                                .await
                                .expect("concurrent fetch_stored_sources");
                            assert!(srcs[0].is_some());
                            live_s2 += 1;
                        }
                    }
                    assert_eq!(
                        live_s2, 1,
                        "s2-000 must stay visible exactly once across merges"
                    );
                    reader_ok_iters.fetch_add(1, Ordering::Relaxed);
                    #[cfg(miri)]
                    if reader_ok_iters.load(Ordering::Relaxed) >= 4 {
                        break;
                    }
                    if stop_reader.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::yield_now();
                }
            });
        })
    };

    // Execute Merge #1 (u1 + u2 -> u12, commit_gen = 3) and Merge #2 (u3 + u4 -> u34, commit_gen = 4).
    let (m1, m2) = rt.block_on(async {
        let m1 = coordinator
            .execute_merge(&[u1, u2], u12, None, &pin_set)
            .await
            .expect("merge 1");
        let _ = manager
            .refresh_from_coordinator(
                &coordinator,
                io.as_ref(),
                Arc::clone(&buf_pool),
                &shard_dir,
                None,
            )
            .await
            .expect("refresh after m1");

        let m2 = coordinator
            .execute_merge(&[u3, u4], u34, None, &pin_set)
            .await
            .expect("merge 2");
        let _ = manager
            .refresh_from_coordinator(
                &coordinator,
                io.as_ref(),
                Arc::clone(&buf_pool),
                &shard_dir,
                None,
            )
            .await
            .expect("refresh after m2");
        (m1, m2)
    });

    stop_reader.store(true, Ordering::Release);
    reader_handle.join().expect("reader thread joined");
    assert!(reader_ok_iters.load(Ordering::Relaxed) >= 1);

    // commit_1 was retired by commit_3 (DEFAULT_RETAIN_PREVIOUS_COMMITS = 1), so u1 & u2 must
    // have been skipped due to old_guard pins!
    let skipped_names: BTreeSet<String> = m1
        .commit_report
        .skipped_pinned_files
        .iter()
        .chain(m2.commit_report.skipped_pinned_files.iter())
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_owned))
        .collect();
    assert!(
        skipped_names.contains(&f1),
        "expected {f1} in skipped_pinned_files, got {skipped_names:?}"
    );
    assert!(
        skipped_names.contains(&f2),
        "expected {f2} in skipped_pinned_files, got {skipped_names:?}"
    );

    // Verify old_guard still reads EVERY original document including `_source` over SimStorageIo!
    rt.block_on(async {
        for (ulid, prefix) in [(u1, "s1"), (u2, "s2"), (u3, "s3"), (u4, "s4")] {
            let seg = old_guard.segment(ulid).expect("old segment alive");
            for d in 0..docs_per_seg {
                let id = format!("{prefix}-{d:03}");
                let entry = seg
                    .id_primary_index(&sec)
                    .lookup(&id)
                    .expect("old doc visible");
                let fetched = seg
                    .fetch_stored_sources(&[entry.doc_id], &sec)
                    .await
                    .expect("old _source readable");
                assert_eq!(
                    fetched[0],
                    Some(Bytes::from(
                        format!(r#"{{"id":"{id}","seg":"{prefix}"}}"#).into_bytes()
                    ))
                );
            }
        }
    });

    // Latest snapshot sees only merged u12 and u34 with deleted s1-000 absent.
    let latest = manager.acquire_snapshot();
    let latest_ulids: BTreeSet<SegmentUlid> =
        latest.segments().iter().map(|s| s.segment_ulid()).collect();
    assert_eq!(latest_ulids, BTreeSet::from([u12, u34]));
    assert!(
        latest
            .segment(u12)
            .expect("u12")
            .id_primary_index(&sec)
            .lookup("s1-000")
            .is_none()
    );
    assert!(
        latest
            .segment(u12)
            .expect("u12")
            .id_primary_index(&sec)
            .lookup("s2-000")
            .is_some()
    );

    // Drop old_guard; u1 & u2 are no longer pinned and Merge #3 must clean them from SimStorageIo.
    drop(old_guard);
    assert!(!pin_set.is_pinned(&f1));
    assert!(!pin_set.is_pinned(&f2));
    assert!(!manager.is_pinned(&f1));

    let m3 = rt.block_on(async {
        let rep = coordinator
            .execute_merge(&[u12, u34], u_all, None, &pin_set)
            .await
            .expect("merge 3");
        let _ = manager
            .refresh_from_coordinator(
                &coordinator,
                io.as_ref(),
                Arc::clone(&buf_pool),
                &shard_dir,
                None,
            )
            .await
            .expect("refresh after m3");
        rep
    });

    let removed_names: BTreeSet<String> = m3
        .commit_report
        .removed_obsolete_files
        .iter()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_owned))
        .collect();
    assert!(
        removed_names.contains(&f1),
        "expected {f1} removed after unpin, got {removed_names:?}"
    );
    assert!(
        removed_names.contains(&f2),
        "expected {f2} removed after unpin, got {removed_names:?}"
    );

    rt.block_on(async {
        let dir_entries: BTreeSet<String> = io
            .read_dir(&shard_dir)
            .await
            .expect("read_dir")
            .into_iter()
            .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_owned))
            .collect();
        assert!(!dir_entries.contains(&f1));
        assert!(!dir_entries.contains(&f2));
        assert!(dir_entries.contains(&qseg_filename(u_all)));
    });

    // Also test in-memory MmapSlice::from_bytes + QsegSegmentReader::from_qseg on QSTF works cleanly.
    let (mem_bytes, _) = build_mergeable_qseg(ulid_from_seed(400), "mem", 4);
    let mem_qseg =
        Arc::new(QsegReader::open_slice(MmapSlice::from_bytes(mem_bytes)).expect("open"));
    let mem_reader = QsegSegmentReader::from_qseg(mem_qseg, None, None).expect("from_qseg");
    let mem_sources = rt
        .block_on(async { mem_reader.fetch_stored_sources(&[0, 3], &sec).await })
        .expect("fetch mem qstf");
    assert_eq!(
        mem_sources[0],
        Some(Bytes::from_static(br#"{"id":"mem-000","seg":"mem"}"#))
    );
    assert_eq!(
        mem_sources[1],
        Some(Bytes::from_static(br#"{"id":"mem-003","seg":"mem"}"#))
    );
}

#[test]
fn scoped_posting_cursor_exposes_block_counts_and_range_impacts() {
    #[cfg(miri)]
    const DOC_COUNT: u32 = 280;
    #[cfg(not(miri))]
    const DOC_COUNT: u32 = 2_400;

    let mut postings_writer = PostingsSectionWriter::new();
    let mut term_dict_writer = TermDictSectionWriter::new();

    // Multi-block term (>= 128 postings) with distinct impacts across blocks.
    let multi_postings: Vec<PostingInput> = (0..DOC_COUNT)
        .filter(|&d| d % 2 == 0)
        .map(|d| {
            let tf = if d < 128 {
                2
            } else if d < 512 {
                7
            } else {
                3
            };
            let norm = if d < 128 { 10 } else { 4 };
            PostingInput::new(d, tf, norm)
        })
        .collect();
    let multi_meta = postings_writer
        .write_term(&multi_postings, true)
        .expect("write multi postings");

    // Tail-only term (< 128 postings).
    let tail_postings: Vec<PostingInput> = (0..10_u32)
        .map(|i| PostingInput::new(i * 10, 4, 3))
        .collect();
    let tail_meta = postings_writer
        .write_term(&tail_postings, true)
        .expect("write tail postings");

    term_dict_writer
        .write_field(
            1,
            u64::from(DOC_COUNT),
            [
                (b"multi".as_slice(), TermMeta::from(&multi_meta)),
                (b"tail".as_slice(), TermMeta::from(&tail_meta)),
            ],
        )
        .expect("write term dict");

    let (td_bytes, _) = term_dict_writer.finish().expect("finish td");
    let post_bytes = postings_writer.finish();

    let mut qseg = QsegWriter::new(ulid_from_seed(501), DOC_COUNT).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 1,
            name: "body".to_owned(),
            field_type: "text".to_owned(),
            multi_valued: false,
            indexed: true,
            doc_values: false,
            stored: false,
            norms: true,
            has_positions: false,
            has_offsets: false,
            analyzer: Some("standard".to_owned()),
            similarity: Some("BM25".to_owned()),
        }],
    })
    .expect("field infos");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, post_bytes)
        .expect("add postings");
    let (bundle, _) = qseg.into_bytes().expect("bundle");
    let reader = QsegSegmentReader::from_qseg(
        Arc::new(QsegReader::open_bytes(bundle).unwrap()),
        None,
        None,
    )
    .expect("reader");
    let sec = SecurityContext::unrestricted();
    let postings = reader.postings(FieldId::new(1), &sec).expect("postings");

    let mut cur = postings.open_cursor(multi_meta).expect("open multi");
    let expected_blocks = multi_postings.len().div_ceil(BLOCK_LEN);
    assert_eq!(cur.total_blocks(), expected_blocks);
    assert_eq!(cur.decoded_block_count(), 0);
    assert!(cur.superblock_impacts(0).is_some());

    // L0 fast-path after advance_shallow.
    let up_to = cur.advance_shallow(0);
    assert!(up_to < DOC_COUNT);
    assert_eq!(cur.decoded_block_count(), 0);
    let mut l0_max_tf = 0_u32;
    cur.for_each_impact_in_range(0, up_to, |imp| {
        l0_max_tf = l0_max_tf.max(imp.freq);
    });
    assert!(l0_max_tf >= 2);

    // Multi-block / global [0, NO_MORE_DOCS] range covers the peak tf=7 across all blocks.
    let mut global_max_tf = 0_u32;
    cur.for_each_impact_in_range(0, NO_MORE_DOCS, |imp| {
        global_max_tf = global_max_tf.max(imp.freq);
    });
    assert_eq!(global_max_tf, 7);

    // Decoding one doc advances decoded_block_count by 1.
    assert_eq!(cur.advance(0), 0);
    assert_eq!(cur.decoded_block_count(), 1);

    // Tail-only term (< 128 postings).
    let tail_cur = postings.open_cursor(tail_meta).expect("open tail");
    assert_eq!(tail_cur.total_blocks(), 1);
    assert_eq!(tail_cur.decoded_block_count(), 1);
    assert!(tail_cur.superblock_impacts(0).is_some());
    let mut tail_impacts = Vec::new();
    tail_cur.for_each_impact_in_range(0, 90, |imp| tail_impacts.push(imp));
    assert_eq!(tail_impacts.len(), 1);
    assert_eq!(tail_impacts[0].freq, 4);
    let mut tail_empty = Vec::new();
    tail_cur.for_each_impact_in_range(91, NO_MORE_DOCS, |imp| tail_empty.push(imp));
    assert!(tail_empty.is_empty());
}

#[test]
fn scoped_dense_bitset_shallow_bounds_and_range_impacts_handle_gaps() {
    // Chunk 0 (0..4096) populated, Chunk 1 (4096..8192) empty, Chunk 2 (8192..12288) populated.
    const DOC_COUNT: u32 = 12_288;
    let dense_postings = vec![
        PostingInput::new(10, 3, 5),
        PostingInput::new(20, 1, 2),
        PostingInput::new(8_200, 9, 4),
        PostingInput::new(8_300, 2, 1),
    ];

    let mut postings_writer = PostingsSectionWriter::new();
    let dense_meta = postings_writer
        .write_term_dense_bitset(&dense_postings, true)
        .expect("write gapped dense bitset");
    let post_bytes = postings_writer.finish();

    let mut qseg = QsegWriter::new(ulid_from_seed(502), DOC_COUNT).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 1,
            name: "body".to_owned(),
            field_type: "text".to_owned(),
            multi_valued: false,
            indexed: true,
            doc_values: false,
            stored: false,
            norms: true,
            has_positions: false,
            has_offsets: false,
            analyzer: Some("standard".to_owned()),
            similarity: Some("BM25".to_owned()),
        }],
    })
    .expect("field infos");
    qseg.add_section(SectionKind::Postings, post_bytes)
        .expect("add postings");
    let (bundle, _) = qseg.into_bytes().expect("bundle");
    let reader = QsegSegmentReader::from_qseg(
        Arc::new(QsegReader::open_bytes(bundle).unwrap()),
        None,
        None,
    )
    .expect("reader");
    let sec = SecurityContext::unrestricted();
    let postings = reader.postings(FieldId::new(1), &sec).expect("postings");

    let mut cur = postings.open_cursor(dense_meta).expect("open dense");
    assert_eq!(cur.total_blocks(), 2);
    assert_eq!(cur.decoded_block_count(), 0);
    assert!(cur.superblock_impacts(0).is_none());

    // Chunk 0 populated.
    let up0 = cur.advance_shallow(0);
    assert_eq!(up0, 4_095);
    assert_eq!(cur.impacts(), &[Impact::new(3, 2)]);

    // Chunk 1 empty: MUST return chunk 1's end (8_191), NOT `last_doc_id` (8_300)!
    let up1 = cur.advance_shallow(4_096);
    assert_eq!(up1, 8_191);
    assert!(cur.impacts().is_empty());

    // Chunk 2 populated: clamped to last_doc_id (8_300).
    let up2 = cur.advance_shallow(8_192);
    assert_eq!(up2, 8_300);
    assert_eq!(cur.impacts(), &[Impact::new(9, 1)]);

    // Range impact queries: single populated, empty gap, and full range.
    let mut c0 = Vec::new();
    cur.for_each_impact_in_range(0, 4_095, |imp| c0.push(imp));
    assert_eq!(c0, vec![Impact::new(3, 2)]);

    let mut c1 = Vec::new();
    cur.for_each_impact_in_range(4_096, 8_191, |imp| c1.push(imp));
    assert!(c1.is_empty());

    let mut all = Vec::new();
    cur.for_each_impact_in_range(0, NO_MORE_DOCS, |imp| all.push(imp));
    assert_eq!(all, vec![Impact::new(3, 2), Impact::new(9, 1)]);

    // After EOF, impacts are cleared and range query yields nothing.
    assert_eq!(cur.advance(8_301), NO_MORE_DOCS);
    assert!(cur.impacts().is_empty());
    let mut after = Vec::new();
    cur.for_each_impact_in_range(0, NO_MORE_DOCS, |imp| after.push(imp));
    assert!(after.is_empty());
}

#[test]
fn uncached_per_request_bitsets_are_released_when_view_drops() {
    use std::sync::{Mutex, Weak};

    struct EphemeralBitsetProvider {
        doc_count: u32,
        issued: Mutex<Vec<Weak<FixedBitset>>>,
        next_none: AtomicUsize,
    }

    impl DlsBitsetProvider for EphemeralBitsetProvider {
        fn dls_bitset(&self, _: SegmentUlid, sec: &SecurityContext) -> Option<Arc<FixedBitset>> {
            if self.next_none.load(Ordering::SeqCst) != 0 {
                return None;
            }
            let DlsFilter::Predicate { expr_hash, .. } = sec.dls else {
                return None;
            };
            let mut bs = FixedBitset::new_empty(self.doc_count);
            bs.set((expr_hash as u32) % self.doc_count);
            let arc = Arc::new(bs);
            self.issued.lock().unwrap().push(Arc::downgrade(&arc));
            Some(arc)
        }
    }

    let doc_count = 16u32;
    let ulid = ulid_from_seed(503);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: Vec::new(),
    })
    .expect("field infos");
    let (bundle, _) = qseg.into_bytes().expect("bundle");
    let qseg = Arc::new(QsegReader::open_bytes(bundle).expect("open"));

    let mut live_docs = LiveDocs::new_all_live(ulid, doc_count).expect("ld");
    live_docs.delete(3).expect("delete 3");
    let live = Arc::new(live_docs);
    let provider = Arc::new(EphemeralBitsetProvider {
        doc_count,
        issued: Mutex::new(Vec::new()),
        next_none: AtomicUsize::new(0),
    });
    let reader = QsegSegmentReader::from_qseg(
        qseg,
        Some(live),
        Some(Arc::clone(&provider) as Arc<dyn DlsBitsetProvider>),
    )
    .expect("reader");

    for i in 0..200u64 {
        let sec = SecurityContext::unrestricted()
            .with_epoch(1)
            .with_dls(DlsFilter::Predicate {
                expr_hash: i,
                raw_query_json: format!(r#"{{"term":{{"owner":"u{i}"}}}}"#),
                has_user_substitution: true,
            });
        let eff = reader.effective_live_docs(&sec);
        let expected = u32::from((i as u32) % doc_count != 3);
        assert_eq!(eff.count_ones(), expected);
        assert_eq!(
            provider
                .issued
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .strong_count(),
            1
        );
        drop(eff);
        assert!(
            provider
                .issued
                .lock()
                .unwrap()
                .iter()
                .all(|w| w.upgrade().is_none()),
            "per-request bitset stayed alive after view drop at iteration {i}"
        );
    }

    // Missing bitset must still expose zero documents.
    provider.next_none.store(1, Ordering::SeqCst);
    let sec = SecurityContext::unrestricted()
        .with_epoch(1)
        .with_dls(DlsFilter::Predicate {
            expr_hash: 1,
            raw_query_json: r#"{"term":{"owner":"missing"}}"#.to_owned(),
            has_user_substitution: true,
        });
    assert_eq!(reader.effective_live_docs(&sec).count_ones(), 0);
}
