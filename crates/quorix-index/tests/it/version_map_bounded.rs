//! `LiveVersionMap` with an installed published-segment lookup: entries of published documents
//! are retired, and every version check still resolves them through the `_id` tables.

#![deny(unsafe_code)]

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use quorix_common::{
    FieldId, PrimaryTerm, QuorixClock, QuorixResult, SegmentUlid, ShardId, SimClock, SimRng,
};
use quorix_index::{
    ConcurrencyCheck, DeleteResultKind, DocOpType, DocumentId, DwptDocument, DwptFieldValue,
    DwptFlushSink, DwptPool, DwptPoolConfig, IdPrimaryIndexReader, IndexOpResult, IndexResultKind,
    PublishedIdLookup, PublishedVersion, QsegFlushSink, VersionType,
};

/// Resolves ids against the in-memory bundles of the segments that were "published" so far.
#[derive(Debug)]
struct SinkLookup {
    sink: Arc<QsegFlushSink>,
    published: Mutex<Vec<SegmentUlid>>,
    probes: AtomicUsize,
}

impl SinkLookup {
    fn publish_all_flushed(&self) -> HashSet<SegmentUlid> {
        let flushed = self.sink.flushed_ulids();
        *self.published.lock().unwrap() = flushed.clone();
        flushed.into_iter().collect()
    }

    fn probes(&self) -> usize {
        self.probes.load(Ordering::Relaxed)
    }
}

impl PublishedIdLookup for SinkLookup {
    fn lookup(&self, id: &str, _hash: u64) -> Option<PublishedVersion> {
        self.probes.fetch_add(1, Ordering::Relaxed);
        let published = self.published.lock().unwrap().clone();
        let mut best: Option<PublishedVersion> = None;
        for ulid in published {
            let reader = self.sink.open_reader(ulid).unwrap()?;
            let Some(entry) = IdPrimaryIndexReader::from_qseg(&reader)
                .ok()
                .and_then(|ids| ids.lookup(id))
            else {
                continue;
            };
            if best.is_none_or(|b| entry.seq_no.as_i64() > b.seq_no.as_i64()) {
                best = Some(PublishedVersion {
                    seq_no: entry.seq_no,
                    primary_term: entry.primary_term,
                    version: entry.version,
                    segment_ulid: ulid,
                    doc_id: entry.doc_id,
                });
            }
        }
        best
    }
}

fn setup() -> (DwptPool, Arc<SinkLookup>) {
    let sink = Arc::new(QsegFlushSink::in_memory());
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let config = DwptPoolConfig::new("bounded", ShardId::new(0), 8 * 1024 * 1024)
        .with_max_active_dwpts(1)
        .with_doc_lock_stripes(16)
        .with_version_map_shards(4);
    let pool = DwptPool::with_clock_and_rng(
        config,
        Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
        clock,
        Box::new(SimRng::from_seed(5)),
        Box::new(SimRng::from_seed(6)),
    )
    .expect("pool");
    let lookup = Arc::new(SinkLookup {
        sink,
        published: Mutex::new(Vec::new()),
        probes: AtomicUsize::new(0),
    });
    assert!(
        pool.live_version_map()
            .set_published_lookup(Arc::clone(&lookup) as Arc<dyn PublishedIdLookup>)
    );
    (pool, lookup)
}

fn write(
    pool: &DwptPool,
    id: DocumentId,
    op_type: DocOpType,
    concurrency: ConcurrencyCheck,
) -> QuorixResult<IndexOpResult> {
    let fields = [(FieldId::new(0), "k", DwptFieldValue::Keyword("v"))];
    pool.index_document(&DwptDocument {
        id,
        op_type,
        concurrency,
        primary_term: PrimaryTerm::INITIAL,
        fields: &fields,
        raw_source: br#"{"k":"v"}"#,
    })
}

fn put(pool: &DwptPool, id: &str) -> QuorixResult<IndexOpResult> {
    write(
        pool,
        DocumentId::user_provided(id).expect("id"),
        DocOpType::Index,
        ConcurrencyCheck::None,
    )
}

fn publish_and_retire(pool: &DwptPool, lookup: &SinkLookup) -> usize {
    pool.refresh().expect("refresh");
    let published = lookup.publish_all_flushed();
    pool.live_version_map()
        .retire_published(|ulid| published.contains(&ulid))
}

#[test]
fn retired_ids_keep_exact_occ_and_version_semantics() {
    let (pool, lookup) = setup();
    let vmap = pool.live_version_map();
    for i in 0..64 {
        let res = put(&pool, &format!("k{i}")).expect("index");
        assert_eq!(res.result, IndexResultKind::Created);
        assert_eq!(res.seq_no.as_i64(), i);
    }
    // A new explicit id costs exactly one lookup in the published segments (validation); the
    // commit that follows under the same docIdLock reuses the answer.
    assert_eq!(lookup.probes(), 64);
    assert_eq!(vmap.len(), 64);

    assert_eq!(publish_and_retire(&pool, &lookup), 64);
    assert!(vmap.is_empty());
    let resolved = vmap.get_or_published("k7").expect("published copy");
    assert_eq!(resolved.seq_no.as_i64(), 7);
    assert_eq!(resolved.version, 1);
    assert!(!resolved.deleted);
    assert!(resolved.segment_ulid.is_some());

    // if_seq_no / if_primary_term against a retired entry.
    let conflict = write(
        &pool,
        DocumentId::user_provided("k7").unwrap(),
        DocOpType::Index,
        ConcurrencyCheck::IfSeqNoAndTerm {
            if_seq_no: 8,
            if_primary_term: 1,
        },
    )
    .expect_err("stale seq_no");
    assert_eq!(conflict.status_code(), 409);
    let updated = write(
        &pool,
        DocumentId::user_provided("k7").unwrap(),
        DocOpType::Index,
        ConcurrencyCheck::IfSeqNoAndTerm {
            if_seq_no: 7,
            if_primary_term: 1,
        },
    )
    .expect("matching seq_no");
    assert_eq!(updated.result, IndexResultKind::Updated);
    assert_eq!(updated.version, 2);
    // The published copy is superseded: its location is tombstoned for the next refresh.
    assert_eq!(vmap.tombstone_count(), 1);
    assert!(vmap.is_unflushed_at("k7", updated.seq_no));

    // create on an existing retired id conflicts, on a new id it succeeds.
    let create_existing = write(
        &pool,
        DocumentId::user_provided("k8").unwrap(),
        DocOpType::Create,
        ConcurrencyCheck::None,
    )
    .expect_err("document exists");
    assert_eq!(create_existing.status_code(), 409);
    let created = write(
        &pool,
        DocumentId::user_provided("fresh").unwrap(),
        DocOpType::Create,
        ConcurrencyCheck::None,
    )
    .expect("create new");
    assert_eq!(created.result, IndexResultKind::Created);

    // external versions compare against the retired version (1).
    let external_low = write(
        &pool,
        DocumentId::user_provided("k9").unwrap(),
        DocOpType::Index,
        ConcurrencyCheck::Version {
            version: 1,
            version_type: VersionType::External,
        },
    )
    .expect_err("external version must be higher");
    assert_eq!(external_low.status_code(), 409);
    let external_gte = write(
        &pool,
        DocumentId::user_provided("k9").unwrap(),
        DocOpType::Index,
        ConcurrencyCheck::Version {
            version: 1,
            version_type: VersionType::ExternalGte,
        },
    )
    .expect("external_gte accepts an equal version");
    assert_eq!(external_gte.version, 1);
}

#[test]
fn delete_tombstones_outlive_retirement() {
    let (pool, lookup) = setup();
    let vmap = pool.live_version_map();
    for i in 0..8 {
        put(&pool, &format!("d{i}")).expect("index");
    }
    publish_and_retire(&pool, &lookup);
    assert!(vmap.is_empty());

    let deleted = pool
        .delete_document("d3", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
        .expect("delete retired doc");
    assert_eq!(deleted.result, DeleteResultKind::Deleted);
    assert_eq!(deleted.version, 2);
    assert!(deleted.tombstoned.is_some());

    // The published copy is still in the id table, but the tombstone entry survives retirement.
    assert_eq!(publish_and_retire(&pool, &lookup), 0);
    assert_eq!(vmap.deleted_len(), 1);
    assert!(vmap.get_or_published("d3").expect("tombstone").deleted);
    let again = pool
        .delete_document("d3", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
        .expect("second delete");
    assert_eq!(again.result, DeleteResultKind::NotFound);
    assert_eq!(again.version, 3);

    // external versions still see the deleted version (3).
    let low = write(
        &pool,
        DocumentId::user_provided("d3").unwrap(),
        DocOpType::Index,
        ConcurrencyCheck::Version {
            version: 3,
            version_type: VersionType::External,
        },
    )
    .expect_err("deleted version is still known");
    assert_eq!(low.status_code(), 409);
    let recreated = put(&pool, "d3").expect("re-index after delete");
    assert_eq!(recreated.result, IndexResultKind::Created);
    assert_eq!(recreated.version, 4);
}

#[test]
fn unpublished_entries_stay_tracked() {
    let (pool, lookup) = setup();
    let vmap = pool.live_version_map();
    put(&pool, "flushed").expect("index");
    pool.refresh().expect("refresh");
    let buffered = put(&pool, "buffered").expect("index");

    // The first segment is flushed but not published yet; the second doc is still in a buffer.
    assert_eq!(vmap.retire_published(|_| false), 0);
    assert_eq!(vmap.len(), 2);

    let published = lookup.publish_all_flushed();
    assert_eq!(vmap.retire_published(|ulid| published.contains(&ulid)), 1);
    assert_eq!(vmap.len(), 1);
    assert!(vmap.is_unflushed_at("buffered", buffered.seq_no));
}

#[test]
fn auto_generated_ids_skip_the_published_lookup() {
    let (pool, lookup) = setup();
    for _ in 0..16 {
        let id = DocumentId::auto_generated(pool.next_auto_id());
        write(&pool, id, DocOpType::Index, ConcurrencyCheck::None).expect("auto id");
    }
    assert_eq!(lookup.probes(), 0);
    assert_eq!(publish_and_retire(&pool, &lookup), 16);
    assert!(pool.live_version_map().is_empty());
}
