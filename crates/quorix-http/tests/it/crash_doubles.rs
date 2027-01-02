//! Engine-level crash, WAL replay, and merge deduplication tests for duplicate live documents.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use hyper::body::Bytes;
use quorix_common::{
    IndexUuid, LocalWalMetadataStore, PrimaryTerm, QuorixResult, SegmentUlid, SeqNo, ShardKey,
    ThreadPoolRegistry,
};
use quorix_http::engine::{NO_SEQ_NO_COVERAGE, NodePersistence, WalBatchEntry, WalOp, WalOpKind};
use quorix_http::replication::{OpKind, ReplicatedOp};
use quorix_http::{DEFAULT_INDEXING_BUFFER_BYTES, SingleNodeEngine};
use quorix_index::{
    IdEntry, IdPrimaryIndexReader, IdPrimaryIndexWriter, LiveDocs, QsegReader, QsegWriter,
    SectionKind, StoredFieldsConfig, StoredFieldsWriter,
};
use quorix_query::{TrackTotalHits, parse_query_dsl};
use quorix_search::SearchRequest;

const MAPPING: &[u8] = br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#;
const INDEX_NAME: &str = "old5";

#[derive(Clone)]
struct CommitSnapshot {
    active_segments: Vec<(SegmentUlid, u32, u64, u128)>,
    del_files: BTreeMap<SegmentUlid, LiveDocs>,
    max_seq_no: i64,
    primary_term: u64,
    global_checkpoint: Option<i64>,
}

#[derive(Default)]
struct DiskState {
    segments: BTreeMap<SegmentUlid, Arc<[u8]>>,
    del_files: BTreeMap<SegmentUlid, LiveDocs>,
    commit: Option<CommitSnapshot>,
    wal: Vec<ReplicatedOp>,
    primary_term: u64,
    global_checkpoint: Option<i64>,
}

impl DiskState {
    fn commit_manifest(
        &mut self,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) {
        let prev_max = self.commit.as_ref().map_or(-1, |c| c.max_seq_no);
        let new_max = if max_seq_no == NO_SEQ_NO_COVERAGE {
            prev_max
        } else {
            i64::try_from(max_seq_no).unwrap_or(i64::MAX).max(prev_max)
        };
        let mut del_files = BTreeMap::new();
        for &(ulid, ..) in active_segments {
            if let Some(live) = self.del_files.get(&ulid) {
                del_files.insert(ulid, live.clone());
            }
        }
        self.primary_term = self.primary_term.max(primary_term).max(1);
        self.commit = Some(CommitSnapshot {
            active_segments: active_segments.to_vec(),
            del_files,
            max_seq_no: new_max,
            primary_term: self.primary_term,
            global_checkpoint: self.global_checkpoint,
        });
    }

    fn wal_above(&self, max_seq_no: i64) -> Vec<ReplicatedOp> {
        let keep_above = self
            .global_checkpoint
            .map_or(max_seq_no, |global| global.min(max_seq_no));
        let mut out: Vec<ReplicatedOp> = self
            .wal
            .iter()
            .filter(|op| i64::try_from(op.seq_no).is_ok_and(|seq| seq > keep_above))
            .cloned()
            .collect();
        out.sort_by_key(|op| op.seq_no);
        out
    }

    fn clone_for_recovery(&self) -> Self {
        Self {
            segments: self.segments.clone(),
            del_files: self.del_files.clone(),
            commit: self.commit.clone(),
            wal: self.wal.clone(),
            primary_term: self.primary_term,
            global_checkpoint: self.global_checkpoint,
        }
    }
}

#[derive(Clone, Default)]
struct DiskDouble {
    state: Arc<Mutex<DiskState>>,
}

impl DiskDouble {
    fn lock(&self) -> std::sync::MutexGuard<'_, DiskState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn put_segment(&self, ulid: SegmentUlid, bytes: Vec<u8>) -> (SegmentUlid, u32, u64, u128) {
        let raw: Arc<[u8]> = Arc::from(bytes.as_slice());
        let qseg = QsegReader::open_bytes(raw).expect("open qseg");
        let doc_count = qseg.doc_count();
        let len = bytes.len() as u64;
        self.lock().segments.insert(ulid, Arc::from(bytes));
        (ulid, doc_count, len, 0)
    }

    fn set_commit(&self, commit: CommitSnapshot) {
        let mut st = self.lock();
        st.del_files = commit.del_files.clone();
        st.primary_term = commit.primary_term;
        st.global_checkpoint = commit.global_checkpoint;
        st.commit = Some(commit);
    }

    fn commit(&self) -> CommitSnapshot {
        self.lock().commit.clone().expect("commit present")
    }

    fn reopen(&self, uuid: IndexUuid, complete_holes: bool) -> Arc<SingleNodeEngine> {
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            IndexUuid::from_bytes([0x5a; 16]),
            "crash-doubles",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = quorix_http::engine_with_store_and_persistence(
            store,
            pools,
            DEFAULT_INDEXING_BUFFER_BYTES,
            Some(Arc::new(self.clone()) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        let meta = engine.create_index(INDEX_NAME, MAPPING).expect("index");
        let key = ShardKey::whole(meta.uuid);
        let _ = uuid;

        let (commit, wal_ops, seg_bytes) = {
            let st = self.lock();
            let commit = st.commit.clone().expect("commit snapshot");
            let wal_ops = st.wal_above(commit.max_seq_no);
            let mut seg_bytes = HashMap::new();
            for &(ulid, ..) in &commit.active_segments {
                let bytes = st.segments.get(&ulid).cloned().expect("segment bytes");
                seg_bytes.insert(PathBuf::from(format!("seg_{ulid}.qseg")), bytes);
            }
            (commit, wal_ops, seg_bytes)
        };
        let segment_paths: Vec<(SegmentUlid, PathBuf, u64, u128)> = commit
            .active_segments
            .iter()
            .map(|&(ulid, _, len, xxh3)| {
                (ulid, PathBuf::from(format!("seg_{ulid}.qseg")), len, xxh3)
            })
            .collect();
        engine
            .restore_unit_from_storage(
                INDEX_NAME,
                key,
                segment_paths,
                commit.del_files.clone(),
                |path| {
                    let bytes = seg_bytes.get(path).cloned().expect("mapped segment");
                    Ok(Arc::new(QsegReader::open_bytes(bytes)?))
                },
            )
            .expect("restore");
        engine
            .finish_unit_recovery(
                INDEX_NAME,
                0,
                commit.max_seq_no,
                commit.primary_term,
                commit.global_checkpoint,
                wal_ops,
                complete_holes,
            )
            .expect("finish recovery");
        engine
    }

    fn committed_live_copies(&self) -> BTreeMap<String, Vec<(SegmentUlid, u32, u64, i64)>> {
        let st = self.lock();
        let Some(commit) = &st.commit else {
            return BTreeMap::new();
        };
        let mut by_id: BTreeMap<String, Vec<(SegmentUlid, u32, u64, i64)>> = BTreeMap::new();
        for &(ulid, ..) in &commit.active_segments {
            let bytes = st.segments.get(&ulid).cloned().expect("seg bytes");
            let qseg = QsegReader::open_bytes(bytes).expect("open qseg");
            let id_bytes = qseg
                .section_bytes(SectionKind::IdPrimaryIndex)
                .expect("id index");
            let id_reader = IdPrimaryIndexReader::open(id_bytes).expect("id reader");
            let live = commit.del_files.get(&ulid);
            for item in id_reader.iter() {
                let (id, entry) = item.expect("id entry");
                if live.is_none_or(|ld| ld.is_live(entry.doc_id)) {
                    by_id.entry(id.to_owned()).or_default().push((
                        ulid,
                        entry.doc_id,
                        entry.version,
                        entry.seq_no.as_i64(),
                    ));
                }
            }
        }
        by_id
    }
}

impl NodePersistence for DiskDouble {
    fn on_index_created(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_index_deleted(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_wal_record(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        let kind = match op.kind {
            WalOpKind::Index => OpKind::Index {
                source: Bytes::copy_from_slice(op.source),
                routing: op.routing.map(str::to_owned),
            },
            WalOpKind::Delete => OpKind::Delete,
            WalOpKind::NoOp => OpKind::NoOp,
        };
        self.lock().wal.push(ReplicatedOp {
            seq_no: op.seq_no,
            primary_term: op.primary_term.max(1),
            version: op.version,
            id: op.id.to_owned(),
            kind,
        });
        Ok(())
    }

    fn on_wal_records_batch(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        primary_term: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        let mut st = self.lock();
        for rec in records {
            let kind = match rec.kind {
                WalOpKind::Index => OpKind::Index {
                    source: rec.canonical_source,
                    routing: rec.routing,
                },
                WalOpKind::Delete => OpKind::Delete,
                WalOpKind::NoOp => OpKind::NoOp,
            };
            st.wal.push(ReplicatedOp {
                seq_no: rec.seq_no,
                primary_term: rec.primary_term.max(primary_term).max(1),
                version: rec.version,
                id: rec.doc_id,
                kind,
            });
        }
        Ok(())
    }

    fn on_checkpoints(
        &self,
        _index: &str,
        _key: ShardKey,
        primary_term: u64,
        global_checkpoint: Option<i64>,
    ) -> QuorixResult<()> {
        let mut st = self.lock();
        st.primary_term = st.primary_term.max(primary_term);
        st.global_checkpoint = match (st.global_checkpoint, global_checkpoint) {
            (Some(old), Some(new)) => Some(old.max(new)),
            (old, new) => new.or(old),
        };
        Ok(())
    }

    fn on_segment_flushed(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        ulid: SegmentUlid,
        _doc_count: u32,
        qseg_bytes: &[u8],
        _file_xxh3_128: u128,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<()> {
        let mut st = self.lock();
        st.segments.insert(ulid, Arc::from(qseg_bytes));
        st.commit_manifest(active_segments, max_seq_no, primary_term);
        Ok(())
    }

    fn on_segments_replaced(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.lock()
            .commit_manifest(active_segments, max_seq_no, primary_term);
        Ok(())
    }

    fn persists_live_docs(&self) -> bool {
        true
    }

    fn persist_live_docs(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        live_docs: &[Arc<LiveDocs>],
    ) -> QuorixResult<()> {
        let mut st = self.lock();
        for live in live_docs {
            st.del_files.insert(live.segment_ulid(), (**live).clone());
        }
        Ok(())
    }
}

fn new_engine(disk: &DiskDouble) -> (Arc<SingleNodeEngine>, IndexUuid) {
    let store = Arc::new(LocalWalMetadataStore::in_memory(
        IndexUuid::from_bytes([0x42; 16]),
        "crash-doubles",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = quorix_http::engine_with_store_and_persistence(
        store,
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        Some(Arc::new(disk.clone()) as Arc<dyn NodePersistence>),
    )
    .expect("engine");
    let uuid = engine
        .create_index(INDEX_NAME, MAPPING)
        .expect("index")
        .uuid;
    (engine, uuid)
}

fn index_op(seq_no: u64, term: u64, version: u64, id: &str, n: u64) -> ReplicatedOp {
    ReplicatedOp {
        seq_no,
        primary_term: term,
        version,
        id: id.to_owned(),
        kind: OpKind::Index {
            source: Bytes::from(format!(r#"{{"n":{n}}}"#)),
            routing: None,
        },
    }
}

fn delete_op(seq_no: u64, term: u64, version: u64, id: &str) -> ReplicatedOp {
    ReplicatedOp {
        seq_no,
        primary_term: term,
        version,
        id: id.to_owned(),
        kind: OpKind::Delete,
    }
}

type SearchHitsById = BTreeMap<String, Vec<(u32, Option<u64>)>>;

fn search_all(engine: &SingleNodeEngine) -> (u64, SearchHitsById) {
    let mut req = SearchRequest::new(
        INDEX_NAME,
        parse_query_dsl(r#"{"match_all":{}}"#).expect("query"),
    );
    req.size = 10_000;
    req.track_total_hits = TrackTotalHits::Count(10_000);
    let resp = engine
        .search(&[INDEX_NAME.to_owned()], &req)
        .expect("search");
    let mut by_id: SearchHitsById = BTreeMap::new();
    for hit in &resp.response.hits {
        let n = hit.source.as_ref().and_then(|s| {
            serde_json::from_slice::<serde_json::Value>(s)
                .ok()
                .and_then(|v| v.get("n")?.as_u64())
        });
        by_id
            .entry(hit.id.clone())
            .or_default()
            .push((hit.doc_id, n));
    }
    (resp.response.total_hits.value, by_id)
}

fn assert_no_duplicates(engine: &SingleNodeEngine, context: &str) -> BTreeMap<String, Option<u64>> {
    let (total, by_id) = search_all(engine);
    let mut unique = BTreeMap::new();
    let mut total_hits = 0u64;
    for (id, copies) in by_id {
        total_hits += copies.len() as u64;
        assert_eq!(
            copies.len(),
            1,
            "{context}: id [{id}] is live {} times: {copies:?}",
            copies.len()
        );
        unique.insert(id, copies[0].1);
    }
    assert_eq!(
        total, total_hits,
        "{context}: total_hits ({total}) != returned hits ({total_hits})"
    );
    unique
}

fn build_raw_segment(ulid: SegmentUlid, docs: &[(&str, u64, u64, u64, u64)]) -> Vec<u8> {
    let mut writer = QsegWriter::new(ulid, docs.len() as u32).expect("writer");
    let mut sf = StoredFieldsWriter::new(StoredFieldsConfig::default()).expect("sf");
    let mut id_writer = IdPrimaryIndexWriter::with_capacity(docs.len());
    for (doc_id, &(id, version, seq_no, term, n)) in docs.iter().enumerate() {
        sf.append_raw_utf8(format!(r#"{{"n":{n}}}"#).as_bytes())
            .expect("append source");
        id_writer
            .add(
                id,
                IdEntry::new(
                    doc_id as u32,
                    version,
                    SeqNo::new(seq_no).expect("seq"),
                    PrimaryTerm::new(term),
                )
                .expect("id entry"),
            )
            .expect("id add");
    }
    writer
        .add_section(SectionKind::StoredFields, sf.finish().expect("sf finish"))
        .expect("add sf");
    id_writer.write_to_qseg(&mut writer).expect("add ids");
    writer.into_bytes().expect("bytes").0
}

#[test]
fn replica_hole_partial_flush_crash_and_replay_keeps_one_live_copy_per_id() {
    let disk = DiskDouble::default();
    let (engine, uuid) = new_engine(&disk);

    // Baseline committed segment S_old covering seq 0..=19.
    let base: Vec<ReplicatedOp> = (0..20u64)
        .map(|i| index_op(i, 1, 1, &format!("d{i}"), i))
        .collect();
    engine
        .apply_replicated_ops(&uuid, 1, base, true)
        .expect("baseline apply");
    engine.flush_index(INDEX_NAME).expect("baseline flush");
    assert_eq!(disk.commit().max_seq_no, 19);

    // Gap at seq 20 keeps local_checkpoint at 19 while 21..=23 flush into S_new.
    // S_old's new .del file is withheld because del_max_seq (23) > durable_seq_floor (19).
    let partial = vec![
        index_op(21, 1, 2, "d0", 210),
        index_op(22, 1, 2, "d1", 220),
        delete_op(23, 1, 2, "d2"),
    ];
    engine
        .apply_replicated_ops(&uuid, 1, partial, true)
        .expect("partial apply");
    let commit = disk.commit();
    assert_eq!(commit.active_segments.len(), 2, "S_new must be committed");
    assert_eq!(
        commit.max_seq_no, 19,
        "commit must stay below the withheld deletes"
    );
    assert!(
        disk.committed_live_copies()["d0"].len() == 2,
        "reproduces split commit: d0 live in S_old and S_new on disk"
    );

    // Crash without close or flush.
    drop(engine);

    // Reopen and replay WAL records above 19 (including the gap op 20 and 21..=23).
    disk.lock().wal.push(index_op(20, 1, 1, "d20", 200));
    let reopened = disk.reopen(uuid, false);
    let reopened_uuid = reopened.get_index_metadata(INDEX_NAME).expect("meta").uuid;
    reopened.refresh_index(INDEX_NAME).expect("refresh");

    let live = assert_no_duplicates(&reopened, "right after crash replay");
    assert_eq!(live.get("d0"), Some(&Some(210)));
    assert_eq!(live.get("d1"), Some(&Some(220)));
    assert!(!live.contains_key("d2"));
    assert_eq!(live.get("d20"), Some(&Some(200)));

    // Later delete and update (like term 7 after full restart) must not resurrect S_old copies.
    reopened
        .apply_replicated_ops(
            &reopened_uuid,
            2,
            vec![delete_op(24, 2, 3, "d1"), index_op(25, 2, 3, "d0", 250)],
            true,
        )
        .expect("post-restart ops");
    let live = assert_no_duplicates(&reopened, "after post-restart delete and update");
    assert_eq!(live.get("d0"), Some(&Some(250)));
    assert!(!live.contains_key("d1"));
    assert!(!live.contains_key("d2"));
    assert_eq!(live.get("d20"), Some(&Some(200)));
    assert_eq!(live.len(), 19);

    // Flushed commit must persist the healed .del files so a second crash stays clean.
    reopened.flush_index(INDEX_NAME).expect("flush healed");
    drop(reopened);
    let second = disk.reopen(uuid, false);
    second.refresh_index(INDEX_NAME).expect("refresh second");
    let live = assert_no_duplicates(&second, "after second crash");
    assert_eq!(live.get("d0"), Some(&Some(250)));
    assert!(!live.contains_key("d1"));
    assert_eq!(live.len(), 19);
}

#[test]
fn replay_delete_removes_all_older_live_copies_across_segments() {
    let disk = DiskDouble::default();
    let s0_ulid = SegmentUlid::from_bytes([1u8; 16]);
    let s1_ulid = SegmentUlid::from_bytes([2u8; 16]);
    let s0 = disk.put_segment(
        s0_ulid,
        build_raw_segment(
            s0_ulid,
            &[
                ("dup_del", 1, 1, 1, 11),
                ("dup_newer", 1, 2, 1, 21),
                ("mid_deleted", 1, 3, 1, 31),
            ],
        ),
    );
    let s1 = disk.put_segment(
        s1_ulid,
        build_raw_segment(
            s1_ulid,
            &[
                ("dup_del", 2, 5, 1, 12),
                ("mid_deleted", 2, 6, 1, 32),
                ("dup_newer", 3, 10, 1, 23),
            ],
        ),
    );
    let mut s1_live = LiveDocs::new_all_live(s1_ulid, 3).expect("live");
    s1_live.delete(1).expect("delete mid_deleted in s1");
    s1_live.advance_del_gen().expect("gen");
    let mut del_files = BTreeMap::new();
    del_files.insert(s1_ulid, s1_live);

    disk.set_commit(CommitSnapshot {
        active_segments: vec![s0, s1],
        del_files,
        max_seq_no: 0,
        primary_term: 1,
        global_checkpoint: None,
    });
    disk.lock().wal = vec![
        delete_op(4, 1, 2, "dup_newer"),
        delete_op(8, 1, 3, "dup_del"),
        delete_op(9, 1, 3, "mid_deleted"),
    ];

    let engine = disk.reopen(IndexUuid::from_bytes([9u8; 16]), false);
    engine.refresh_index(INDEX_NAME).expect("refresh");
    let live = assert_no_duplicates(&engine, "replay deletes across older segments");
    assert_eq!(live.len(), 1);
    assert_eq!(live.get("dup_newer"), Some(&Some(23)));
}

#[test]
fn forcemerge_heals_preexisting_doubled_docs_without_orphans() {
    let disk = DiskDouble::default();
    let s0_ulid = SegmentUlid::from_bytes([3u8; 16]);
    let s1_ulid = SegmentUlid::from_bytes([4u8; 16]);
    let s0 = disk.put_segment(
        s0_ulid,
        build_raw_segment(s0_ulid, &[("x", 1, 1, 1, 100), ("keep", 1, 2, 1, 1)]),
    );
    let s1 = disk.put_segment(s1_ulid, build_raw_segment(s1_ulid, &[("x", 2, 20, 1, 200)]));
    disk.set_commit(CommitSnapshot {
        active_segments: vec![s0, s1],
        del_files: BTreeMap::new(),
        max_seq_no: 20,
        primary_term: 1,
        global_checkpoint: None,
    });

    let engine = disk.reopen(IndexUuid::from_bytes([8u8; 16]), false);
    engine
        .forcemerge_indices(&[INDEX_NAME.to_owned()], Some(1), false, true)
        .expect("forcemerge");
    engine.refresh_index(INDEX_NAME).expect("refresh");

    let live = assert_no_duplicates(&engine, "after forcemerge healing");
    assert_eq!(live.len(), 2);
    assert_eq!(live.get("x"), Some(&Some(200)));
    assert_eq!(live.get("keep"), Some(&Some(1)));
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % bound
    }
}

#[test]
fn randomized_ops_flush_merge_recovery_and_crash_match_model() {
    let mut rng = Lcg(0xC0A5_1006);
    let mut disk = DiskDouble::default();
    let (mut engine, mut uuid) = new_engine(&disk);
    let mut model: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();
    let mut versions: BTreeMap<String, u64> = BTreeMap::new();
    let mut all_ops: BTreeMap<u64, ReplicatedOp> = BTreeMap::new();
    let mut held_back: BTreeMap<u64, ReplicatedOp> = BTreeMap::new();
    let mut next_seq = 0u64;
    let mut term = 1u64;

    let apply_model =
        |model: &mut BTreeMap<String, (u64, u64, u64)>, op: &ReplicatedOp| match &op.kind {
            OpKind::Index { source, .. } => {
                let n = serde_json::from_slice::<serde_json::Value>(source).expect("json")["n"]
                    .as_u64()
                    .expect("n");
                model.insert(op.id.clone(), (n, op.version, op.seq_no));
            }
            OpKind::Delete => {
                model.remove(&op.id);
            }
            OpKind::NoOp => {}
        };

    let flush_held = |engine: &SingleNodeEngine,
                      uuid: &IndexUuid,
                      held_back: &mut BTreeMap<u64, ReplicatedOp>,
                      model: &mut BTreeMap<String, (u64, u64, u64)>| {
        if held_back.is_empty() {
            return;
        }
        let ops: Vec<ReplicatedOp> = std::mem::take(held_back).into_values().collect();
        for op in &ops {
            apply_model(model, op);
        }
        let t = ops.iter().map(|op| op.primary_term).max().unwrap_or(1);
        engine
            .apply_replicated_ops(uuid, t, ops, true)
            .expect("flush held ops");
    };

    for step in 0..240u64 {
        match rng.next(12) {
            0..=5 => {
                let batch_len = 1 + rng.next(4);
                let mut batch = Vec::new();
                for _ in 0..batch_len {
                    let id = format!("k{}", rng.next(16));
                    let ver = versions.entry(id.clone()).or_insert(0);
                    *ver += 1;
                    let seq = next_seq;
                    next_seq += 1;
                    let op = if rng.next(5) == 0 {
                        delete_op(seq, term, *ver, &id)
                    } else {
                        index_op(seq, term, *ver, &id, step * 10 + seq)
                    };
                    all_ops.insert(seq, op.clone());
                    // Occasionally withhold one op to leave a replica checkpoint hole.
                    if rng.next(4) == 0 {
                        held_back.insert(seq, op);
                    } else {
                        batch.push(op);
                    }
                }
                if !batch.is_empty() {
                    engine
                        .apply_replicated_ops(&uuid, term, batch, rng.next(2) == 0)
                        .expect("apply batch");
                }
            }
            6 => {
                engine.refresh_index(INDEX_NAME).expect("refresh");
            }
            7 => {
                engine.flush_index(INDEX_NAME).expect("flush");
            }
            8 => {
                engine
                    .forcemerge_indices(&[INDEX_NAME.to_owned()], Some(1), false, false)
                    .expect("merge");
            }
            9 => {
                // Deliver held-back ops, crash without close, reopen, and check against model.
                flush_held(&engine, &uuid, &mut held_back, &mut model);
                for op in all_ops.values() {
                    apply_model(&mut model, op);
                }
                drop(engine);
                engine = disk.reopen(uuid, false);
                uuid = engine.get_index_metadata(INDEX_NAME).expect("meta").uuid;
                engine.refresh_index(INDEX_NAME).expect("refresh");
                let live = assert_no_duplicates(&engine, &format!("crash at step {step}"));
                let expected_ids: BTreeSet<String> = model.keys().cloned().collect();
                let got_ids: BTreeSet<String> = live.keys().cloned().collect();
                assert_eq!(got_ids, expected_ids, "step {step}");
                for (id, &(n, ver, seq)) in &model {
                    assert_eq!(live.get(id), Some(&Some(n)), "step {step} id {id}");
                    let doc = engine
                        .get_doc(INDEX_NAME, id, true, false)
                        .expect("get")
                        .expect("present");
                    assert_eq!((doc.version, doc.seq_no), (ver, seq as i64), "id {id}");
                }
                term += 1;
            }
            10 => {
                // Crash while holes are still open, then replay the full WAL including the holes.
                drop(engine);
                for op in std::mem::take(&mut held_back).into_values() {
                    disk.lock().wal.push(op);
                }
                engine = disk.reopen(uuid, false);
                uuid = engine.get_index_metadata(INDEX_NAME).expect("meta").uuid;
                engine.refresh_index(INDEX_NAME).expect("refresh");
                for op in all_ops.values() {
                    apply_model(&mut model, op);
                }
                let live = assert_no_duplicates(&engine, &format!("hole crash at step {step}"));
                for (id, &(n, _, _)) in &model {
                    assert_eq!(live.get(id), Some(&Some(n)), "hole step {step} id {id}");
                }
                assert_eq!(live.len(), model.len(), "hole step {step}");
                term += 1;
            }
            _ => {
                // Peer recovery: snapshot committed files into a fresh node disk and replay ops.
                engine.flush_index(INDEX_NAME).expect("source flush");
                let source_state = disk.lock().clone_for_recovery();
                let committed = source_state.commit.as_ref().map_or(-1, |c| c.max_seq_no);
                drop(engine);
                let new_disk = DiskDouble::default();
                {
                    let mut dst = new_disk.lock();
                    dst.segments = source_state.segments;
                    dst.del_files = source_state.del_files;
                    dst.commit = source_state.commit;
                    dst.primary_term = source_state.primary_term;
                    dst.global_checkpoint = None;
                    dst.wal = all_ops
                        .values()
                        .filter(|op| i64::try_from(op.seq_no).is_ok_and(|s| s > committed))
                        .cloned()
                        .collect();
                }
                disk = new_disk;
                engine = disk.reopen(uuid, false);
                uuid = engine.get_index_metadata(INDEX_NAME).expect("meta").uuid;
                held_back.clear();
                engine.refresh_index(INDEX_NAME).expect("refresh");
                assert_no_duplicates(&engine, &format!("peer recovery at step {step}"));
            }
        }
    }

    flush_held(&engine, &uuid, &mut held_back, &mut model);
    for op in all_ops.values() {
        apply_model(&mut model, op);
    }
    engine.flush_index(INDEX_NAME).expect("final flush");
    drop(engine);
    let final_engine = disk.reopen(uuid, false);
    final_engine
        .refresh_index(INDEX_NAME)
        .expect("final refresh");
    let live = assert_no_duplicates(&final_engine, "final");
    assert_eq!(live.len(), model.len());
    for (id, &(n, ver, seq)) in &model {
        assert_eq!(live.get(id), Some(&Some(n)), "final id {id}");
        let doc = final_engine
            .get_doc(INDEX_NAME, id, true, false)
            .expect("get")
            .expect("present");
        assert_eq!((doc.version, doc.seq_no), (ver, seq as i64), "final {id}");
    }
}
