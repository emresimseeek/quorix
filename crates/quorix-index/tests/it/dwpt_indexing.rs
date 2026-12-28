//! Integration tests for `DwptBuffer`, `DwptPool` 80% auto-flush, `LiveVersionMap` OCC,
//! and `.qseg` v1.2 flush round-trips.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{FieldId, PrimaryTerm, QuorixClock, QuorixError, ShardId, SimClock, SimRng};
use quorix_index::{
    ConcurrencyCheck, DocOpType, DocumentId, DwptDocument, DwptFieldValue, DwptFlushSink, DwptPool,
    DwptPoolConfig, IdPrimaryIndexReader, IndexResultKind, NormsSectionReader, QsegFlushSink,
    QsegReader, StoredFieldsSectionReader, VersionType, byte4_to_int,
};
use quorix_storage::SOURCE_CODEC_RAW_UTF8;

fn make_sim_pool(config: DwptPoolConfig) -> (DwptPool, Arc<QsegFlushSink>) {
    let sink = Arc::new(QsegFlushSink::in_memory());
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let pool = DwptPool::with_clock_and_rng(
        config,
        Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
        clock,
        Box::new(SimRng::from_seed(101)),
        Box::new(SimRng::from_seed(202)),
    )
    .expect("construct sim DwptPool");
    (pool, sink)
}

#[test]
fn memory_cap_auto_flush_bounds_ram_and_produces_readable_qsegs() {
    #[cfg(not(miri))]
    const BUFFER_BYTES: usize = 256 * 1024;
    #[cfg(miri)]
    const BUFFER_BYTES: usize = 64 * 1024;

    #[cfg(not(miri))]
    const DOC_COUNT: usize = 800;
    #[cfg(miri)]
    const DOC_COUNT: usize = 160;

    let config = DwptPoolConfig::new("logs-autoflush", ShardId::new(0), BUFFER_BYTES)
        .with_flush_threshold_ratio(0.80)
        .with_max_active_dwpts(4)
        .with_doc_lock_stripes(64)
        .with_version_map_shards(16);
    assert_eq!(config.flush_threshold_bytes(), (BUFFER_BYTES * 4) / 5);

    let (pool, sink) = make_sim_pool(config);
    let pad = "x".repeat(1200);
    let mut total_flushed_bytes = 0usize;
    let mut auto_flush_events = Vec::new();
    let mut doc_ids = Vec::with_capacity(DOC_COUNT);

    for i in 0..DOC_COUNT {
        let msg = format!("request completed smoothly service node alpha {i} {pad}");
        let raw_source = format!(r#"{{"i":{i},"msg":"{msg}","ok":true}}"#);
        let fields = [
            (FieldId::new(0), "message", DwptFieldValue::Text(&msg)),
            (FieldId::new(1), "service", DwptFieldValue::Keyword("edge")),
            (FieldId::new(2), "status", DwptFieldValue::Long(200)),
            (
                FieldId::new(3),
                "@timestamp",
                DwptFieldValue::DateEpochMillis(1_700_000_000_000 + i as i64),
            ),
        ];
        let id = DocumentId::user_provided(format!("doc-{i:06}")).expect("valid id");
        let res = pool
            .index_document(&DwptDocument {
                id,
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &fields,
                raw_source: raw_source.as_bytes(),
            })
            .expect("index document");
        doc_ids.push(res.id);
        // The byte total covers every flush of the write, so it is never below the last one.
        assert_eq!(res.auto_flushed.is_none(), res.auto_flushed_bytes == 0);
        if let Some(info) = &res.auto_flushed {
            assert!(res.auto_flushed_bytes >= info.qseg_bytes_len);
        }
        if let Some(info) = res.auto_flushed {
            total_flushed_bytes += info.bytes_flushed;
            auto_flush_events.push(info);
        }
    }

    assert!(
        auto_flush_events.len() >= 4,
        "expected >= 4 automatic flushes, got {}",
        auto_flush_events.len()
    );
    assert!(
        total_flushed_bytes > BUFFER_BYTES * 4,
        "expected sustained ingestion > 4x buffer cap"
    );

    let stats = pool.stats();
    assert!(
        stats.peak_buffered_bytes <= BUFFER_BYTES,
        "peak buffered bytes ({}) exceeded cap ({BUFFER_BYTES})",
        stats.peak_buffered_bytes
    );
    assert!(
        stats.total_buffered_bytes < BUFFER_BYTES,
        "active buffered bytes ({}) should remain strictly below cap ({BUFFER_BYTES})",
        stats.total_buffered_bytes
    );
    assert_eq!(stats.auto_flushes as usize, auto_flush_events.len());

    let trailing = pool.refresh().expect("refresh remaining");
    let all_flushed_ulids = sink.flushed_ulids();
    assert_eq!(
        all_flushed_ulids.len(),
        auto_flush_events.len() + trailing.len()
    );
    assert_eq!(pool.total_buffered_bytes(), 0);

    let live_map = pool.live_version_map();
    assert_eq!(live_map.local_checkpoint(), live_map.max_seq_no());
    assert_eq!(live_map.max_seq_no().as_i64(), DOC_COUNT as i64 - 1);

    let mut total_docs_in_qsegs = 0u32;
    for ulid in &all_flushed_ulids {
        let slice = sink.flushed_slice(*ulid).expect("slice exists");
        let reader = QsegReader::open_slice(slice).expect("QsegReader::open_slice");
        reader.verify_full_file_xxh3_128().expect("file xxh3_128");

        let field_infos = reader
            .read_field_infos()
            .expect("read field infos")
            .expect("FIELD_INFOS present");
        assert!(field_infos.field_by_name("message").is_some());
        assert!(field_infos.field_by_name("service").is_some());
        assert!(field_infos.field_by_name("status").is_some());
        assert!(field_infos.field_by_name("@timestamp").is_some());

        let id_reader = IdPrimaryIndexReader::from_qseg(&reader).expect("ID_PRIMARY_INDEX");
        assert_eq!(id_reader.entry_count(), reader.doc_count());
        let norms_decoded = quorix_index::decode_norms_bytes(
            reader
                .section_bytes(quorix_index::SectionKind::Norms)
                .expect("NORMS bytes"),
        )
        .expect("decode NORMS");
        let norms = NormsSectionReader::open(&norms_decoded).expect("NORMS");
        let msg_norms = norms.norms_for_field(FieldId::new(0)).expect("msg norms");
        let stored = StoredFieldsSectionReader::from_qseg(&reader).expect("STORED_FIELDS");

        for item in id_reader.iter() {
            let (id_str, entry) = item.expect("decode ID_PRIMARY_INDEX entry");
            let live = live_map
                .get_or_published(id_str)
                .expect("id tracked in LiveVersionMap");
            assert!(!live.deleted);
            assert_eq!(live.seq_no, entry.seq_no);
            assert_eq!(live.segment_ulid, Some(*ulid));
            assert_eq!(live.doc_id, Some(entry.doc_id));
            assert!(byte4_to_int(msg_norms[entry.doc_id as usize]) >= 7);
            let (codec, body) = stored.source_record(entry.doc_id).expect("stored source");
            assert_eq!(codec, SOURCE_CODEC_RAW_UTF8);
            assert!(body.starts_with(br#"{"i":"#));
        }

        assert_eq!(reader.footer().field_stats.len(), 1);
        assert_eq!(reader.footer().min_max_stats.len(), 4);
        total_docs_in_qsegs += reader.doc_count();
    }
    assert_eq!(total_docs_in_qsegs, DOC_COUNT as u32);
    assert_eq!(doc_ids.len(), DOC_COUNT);
}

#[test]
fn optimistic_concurrency_version_conflicts_match_opensearch_409_envelope() {
    let config = DwptPoolConfig::new("orders", ShardId::new(3), 512 * 1024)
        .with_index_uuid("F3ordersUUID")
        .with_doc_lock_stripes(64)
        .with_version_map_shards(16);
    let (pool, sink) = make_sim_pool(config);

    let assert_409 = |err: QuorixError, expected_reason_substr: &str| {
        assert_eq!(err.status_code(), 409);
        assert_eq!(err.error_type(), "version_conflict_engine_exception");
        let env = err.to_envelope();
        assert_eq!(env.status, 409);
        assert_eq!(env.error.error_type, "version_conflict_engine_exception");
        assert_eq!(env.error.index.as_deref(), Some("orders"));
        assert_eq!(env.error.index_uuid.as_deref(), Some("F3ordersUUID"));
        assert_eq!(env.error.shard.as_deref(), Some("3"));
        let json = env.to_json_string().expect("serialize 409 envelope");
        assert!(json.contains(r#""type":"version_conflict_engine_exception""#));
        assert!(json.contains(r#""index":"orders""#));
        assert!(json.contains(r#""shard":"3""#));
        assert!(json.contains(r#""status":409"#));
        assert!(
            json.contains(expected_reason_substr),
            "expected '{expected_reason_substr}' in {json}"
        );
    };

    let fields = [(FieldId::new(0), "note", DwptFieldValue::Text("order one"))];
    let doc = |op_type, concurrency, primary_term| DwptDocument {
        id: DocumentId::user_provided("ord-1").expect("id"),
        op_type,
        concurrency,
        primary_term,
        fields: &fields,
        raw_source: br#"{"note":"order one"}"#,
    };

    // Missing document fails if_seq_no >= 0.
    let err = pool
        .index_document(&doc(
            DocOpType::Index,
            ConcurrencyCheck::IfSeqNoAndTerm {
                if_seq_no: 0,
                if_primary_term: 1,
            },
            PrimaryTerm::INITIAL,
        ))
        .expect_err("missing doc conflict");
    assert_409(err, "no document was found");

    // Create succeeds with if_seq_no = -2, if_primary_term = 0.
    let created = pool
        .index_document(&doc(
            DocOpType::Create,
            ConcurrencyCheck::IfSeqNoAndTerm {
                if_seq_no: -2,
                if_primary_term: 0,
            },
            PrimaryTerm::INITIAL,
        ))
        .expect("create");
    assert_eq!(created.seq_no.as_i64(), 0);
    assert_eq!(created.version, 1);
    assert_eq!(created.result, IndexResultKind::Created);

    // Duplicate Create fails with 409.
    let err = pool
        .index_document(&doc(
            DocOpType::Create,
            ConcurrencyCheck::None,
            PrimaryTerm::INITIAL,
        ))
        .expect_err("create conflict");
    assert_409(err, "document already exists");

    // if_seq_no mismatch fails with 409.
    let err = pool
        .index_document(&doc(
            DocOpType::Index,
            ConcurrencyCheck::IfSeqNoAndTerm {
                if_seq_no: 7,
                if_primary_term: 1,
            },
            PrimaryTerm::INITIAL,
        ))
        .expect_err("seq mismatch");
    assert_409(err, "required seqNo [7], primary term [1]");

    // if_primary_term mismatch fails with 409.
    let err = pool
        .index_document(&doc(
            DocOpType::Index,
            ConcurrencyCheck::IfSeqNoAndTerm {
                if_seq_no: 0,
                if_primary_term: 9,
            },
            PrimaryTerm::INITIAL,
        ))
        .expect_err("term mismatch");
    assert_409(err, "required seqNo [0], primary term [9]");

    // External version equal or lower fails; ExternalGte equal succeeds.
    let err = pool
        .index_document(&doc(
            DocOpType::Index,
            ConcurrencyCheck::Version {
                version: 1,
                version_type: VersionType::External,
            },
            PrimaryTerm::INITIAL,
        ))
        .expect_err("external equal");
    assert_409(err, "higher or equal to the one provided [1]");

    let ext_gte = pool
        .index_document(&doc(
            DocOpType::Index,
            ConcurrencyCheck::Version {
                version: 1,
                version_type: VersionType::ExternalGte,
            },
            PrimaryTerm::INITIAL,
        ))
        .expect("external_gte equal");
    assert_eq!(ext_gte.version, 1);

    let err = pool
        .index_document(&doc(
            DocOpType::Index,
            ConcurrencyCheck::Version {
                version: 0,
                version_type: VersionType::ExternalGte,
            },
            PrimaryTerm::INITIAL,
        ))
        .expect_err("external_gte zero");
    assert_409(err, "higher than the one provided [0]");

    let ext_hi = pool
        .index_document(&doc(
            DocOpType::Index,
            ConcurrencyCheck::Version {
                version: 5,
                version_type: VersionType::External,
            },
            PrimaryTerm::INITIAL,
        ))
        .expect("external higher");
    assert_eq!(ext_hi.version, 5);

    let err = pool
        .index_document(&doc(
            DocOpType::Index,
            ConcurrencyCheck::Version {
                version: 4,
                version_type: VersionType::ExternalGte,
            },
            PrimaryTerm::INITIAL,
        ))
        .expect_err("external_gte lower");
    assert_409(err, "higher than the one provided [4]");

    let flushed = pool.refresh().expect("flush");
    assert_eq!(flushed.len(), 1);
    let seg_ulid = flushed[0].segment_ulid;
    let reader = sink.open_reader(seg_ulid).expect("open").expect("present");
    let id_reader = IdPrimaryIndexReader::from_qseg(&reader).expect("id reader");
    let flushed_entry = id_reader.lookup("ord-1").expect("lookup");
    assert_eq!(flushed_entry.version, 5);

    // Delete marks tombstone for flushed doc and increments version to 6.
    let del = pool
        .delete_document("ord-1", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
        .expect("delete");
    assert_eq!(del.version, 6);
    assert_eq!(del.tombstoned, Some((seg_ulid, flushed_entry.doc_id)));
    let live_map = pool.live_version_map();
    assert!(live_map.is_tombstoned(seg_ulid, flushed_entry.doc_id));

    // Recreate after delete succeeds and increments version to 7.
    let recreated = pool
        .index_document(&doc(
            DocOpType::Create,
            ConcurrencyCheck::None,
            PrimaryTerm::INITIAL,
        ))
        .expect("recreate");
    assert_eq!(recreated.result, IndexResultKind::Created);
    assert_eq!(recreated.version, 7);
}

#[cfg(not(miri))]
#[test]
fn multi_threaded_dwpt_pool_stress_zero_lost_docs_and_consistent_version_map() {
    use std::sync::Barrier;
    use std::thread;

    const THREADS: usize = 8;
    const AUTO_DOCS_PER_THREAD: usize = 200;
    const HOT_DOCS_PER_THREAD: usize = 80;
    const HOT_KEY_SPACE: usize = 24;

    let config = DwptPoolConfig::new("stress-idx", ShardId::new(0), 512 * 1024)
        .with_flush_threshold_ratio(0.80)
        .with_max_active_dwpts(THREADS);
    let (pool, sink) = make_sim_pool(config);
    let pool = Arc::new(pool);
    let barrier = Arc::new(Barrier::new(THREADS));

    let mut handles = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        let pool = Arc::clone(&pool);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let mut auto_acks = Vec::with_capacity(AUTO_DOCS_PER_THREAD);
            barrier.wait();

            for i in 0..AUTO_DOCS_PER_THREAD {
                let msg = format!("worker {tid} event {i} indexed smoothly across shards");
                let raw = format!(r#"{{"t":{tid},"i":{i},"msg":"{msg}"}}"#);
                let fields = [
                    (FieldId::new(0), "message", DwptFieldValue::Text(&msg)),
                    (FieldId::new(1), "worker", DwptFieldValue::Long(tid as i64)),
                ];
                let res = pool
                    .index_document(&DwptDocument {
                        id: DocumentId::auto_generated(pool.next_auto_id()),
                        op_type: DocOpType::Index,
                        concurrency: ConcurrencyCheck::None,
                        primary_term: PrimaryTerm::INITIAL,
                        fields: &fields,
                        raw_source: raw.as_bytes(),
                    })
                    .expect("auto-id write");
                auto_acks.push((res.id, res.seq_no, res.version));
            }

            for j in 0..HOT_DOCS_PER_THREAD {
                let key = format!("hot-{}", (tid * 7 + j) % HOT_KEY_SPACE);
                let raw = format!(r#"{{"t":{tid},"j":{j},"key":"{key}"}}"#);
                let fields = [
                    (
                        FieldId::new(0),
                        "message",
                        DwptFieldValue::Text("hot upsert"),
                    ),
                    (FieldId::new(1), "worker", DwptFieldValue::Long(tid as i64)),
                ];
                pool.index_document(&DwptDocument {
                    id: DocumentId::user_provided(&key).expect("hot key"),
                    op_type: DocOpType::Index,
                    concurrency: ConcurrencyCheck::None,
                    primary_term: PrimaryTerm::INITIAL,
                    fields: &fields,
                    raw_source: raw.as_bytes(),
                })
                .expect("hot upsert");

                if j % 5 == 0 {
                    let del_key = format!("hot-{}", (tid + j) % 8);
                    pool.delete_document(&del_key, PrimaryTerm::INITIAL, ConcurrencyCheck::None)
                        .expect("hot delete");
                }
            }

            auto_acks
        }));
    }

    let mut all_auto_acks = Vec::with_capacity(THREADS * AUTO_DOCS_PER_THREAD);
    for handle in handles {
        all_auto_acks.extend(handle.join().expect("worker panic"));
    }

    let _ = pool.refresh().expect("final refresh");
    assert_eq!(pool.total_buffered_bytes(), 0);

    let stats = pool.stats();
    assert_eq!(
        stats.auto_id_fast_path_ops,
        (THREADS * AUTO_DOCS_PER_THREAD) as u64
    );
    assert_eq!(
        stats.docs_indexed,
        (THREADS * (AUTO_DOCS_PER_THREAD + HOT_DOCS_PER_THREAD)) as u64
    );

    let live_map = pool.live_version_map();
    assert_eq!(live_map.local_checkpoint(), live_map.max_seq_no());

    // Build lookup map of every flushed (segment_ulid, doc_id) -> IdEntry.
    let ulids = sink.flushed_ulids();
    assert!(!ulids.is_empty());
    let mut seen_live_locations = std::collections::HashSet::new();

    for ulid in &ulids {
        let reader = sink.open_reader(*ulid).expect("open").expect("present");
        reader.verify_full_file_xxh3_128().expect("hash valid");
        let id_reader = IdPrimaryIndexReader::from_qseg(&reader).expect("id reader");
        for item in id_reader.iter() {
            let (id_str, entry) = item.expect("decode ID_PRIMARY_INDEX entry");
            let live = live_map
                .get_or_published(id_str)
                .expect("entry in LiveVersionMap");
            if !live.deleted && live.seq_no == entry.seq_no {
                assert_eq!(live.segment_ulid, Some(*ulid));
                assert_eq!(live.doc_id, Some(entry.doc_id));
                seen_live_locations.insert(id_str.to_owned());
            } else {
                assert!(
                    live_map.is_tombstoned(*ulid, entry.doc_id),
                    "stale/deleted flushed doc ({id_str}, {ulid}, {}) must be tombstoned",
                    entry.doc_id
                );
            }
        }
    }

    // Zero lost acknowledged auto-generated docs.
    for (id, seq_no, version) in all_auto_acks {
        let live = live_map
            .get_or_published(&id)
            .expect("auto doc in LiveVersionMap");
        assert!(!live.deleted);
        assert_eq!(live.seq_no, seq_no);
        assert_eq!(live.version, version);
        assert!(
            seen_live_locations.contains(&id),
            "acknowledged auto doc {id} missing from flushed .qseg bundles"
        );
    }
}

#[cfg(not(miri))]
#[tokio::test]
async fn storage_io_on_disk_flush_round_trip() {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use quorix_index::verify_file_xxh3_128_streaming;
    use quorix_storage::{AlignedBufPool, BlockingStorageIo, OpenFlags, ReactorConfig, StorageIo};

    static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("epoch")
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "quorix_dwpt_{label}_{}_{seq}_{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let dir = TempDir::new("storage");
    let config =
        DwptPoolConfig::new("disk-idx", ShardId::new(0), 256 * 1024).with_max_active_dwpts(2);
    let (pool, _sink) = make_sim_pool(config);

    let fields = [
        (
            FieldId::new(0),
            "message",
            DwptFieldValue::Text("durable segment flush"),
        ),
        (FieldId::new(1), "latency", DwptFieldValue::Double(12.5)),
    ];
    let res = pool
        .index_document(&DwptDocument {
            id: DocumentId::user_provided("disk-1").expect("id"),
            op_type: DocOpType::Create,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::INITIAL,
            fields: &fields,
            raw_source: br#"{"message":"durable segment flush","latency":12.5}"#,
        })
        .expect("index");
    assert_eq!(res.result, IndexResultKind::Created);

    let io = BlockingStorageIo::new(ReactorConfig::default()).expect("BlockingStorageIo");
    let buf_pool = AlignedBufPool::new();
    let flushed = pool
        .refresh_to_storage(&io, &buf_pool, &dir.0)
        .await
        .expect("refresh_to_storage");
    assert_eq!(flushed.len(), 1);
    let info = &flushed[0];
    let path = info.path.as_ref().expect("on-disk path set");

    let reader = QsegReader::open_from_storage(&io, path)
        .await
        .expect("open_from_storage");
    assert_eq!(reader.doc_count(), 1);
    assert_eq!(reader.segment_ulid(), info.segment_ulid);
    let id_reader = IdPrimaryIndexReader::from_qseg(&reader).expect("id reader");
    assert_eq!(id_reader.lookup("disk-1").expect("found").doc_id, 0);
    let stored = StoredFieldsSectionReader::from_qseg(&reader).expect("stored reader");
    assert_eq!(
        stored.source_record(0),
        Some((
            SOURCE_CODEC_RAW_UTF8,
            br#"{"message":"durable segment flush","latency":12.5}"#.as_slice()
        ))
    );

    let file = io
        .open_buffered(path, OpenFlags::read_only())
        .await
        .expect("open buffered");
    let digest = verify_file_xxh3_128_streaming(&file, &buf_pool)
        .await
        .expect("streaming verify");
    assert_eq!(digest, info.file_xxh3_128);
}
