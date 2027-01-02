//! Randomized crash, merge, recovery, and two-copy resync models running over the real
//! production persistence layer (`DiskNodePersistence`, `on_disk = true` via `ShardSegmentFiles`).
//!
//! Seeds can be overridden with `LCG_SEED=<u64>` (decimal or `0x...`) and step count with
//! `CRASH_STEPS=<u64>`. Every assertion prints the active seed.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use quorix_cli::cluster::resync::{promoted_checkpoint, start_checkpoint};
use quorix_cli::{DEFAULT_WAL_SEGMENT_BYTES, DiskNodePersistence};
use quorix_common::{
    ClusterStateDelta, IndexUuid, LocalWalMetadataStore, QuorixResult, ShardKey, ThreadPoolRegistry,
};
use quorix_http::Bytes;
use quorix_http::replication::{OpBatch, OpKind, ReplicatedOp, ReplicationHook, ShardAck};
use quorix_http::{DEFAULT_INDEXING_BUFFER_BYTES, NodePersistence, SingleNodeEngine, WriteOptions};
use quorix_search::SearchRequest;
use quorix_search::quorix_query::{TrackTotalHits, parse_query_dsl};

const INDEX_NAME: &str = "model";
const MAPPING: &[u8] = br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#;
const DEFAULT_SEED: u64 = 0xC0A5_1006;

fn parse_seed() -> u64 {
    std::env::var("LCG_SEED")
        .ok()
        .and_then(|s| {
            let trimmed = s.trim();
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                u64::from_str_radix(hex, 16).ok()
            } else {
                trimmed.parse::<u64>().ok()
            }
        })
        .unwrap_or(DEFAULT_SEED)
}

fn parse_steps(default_steps: u64) -> u64 {
    std::env::var("CRASH_STEPS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(default_steps)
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

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "quorix-crash-model-{tag}-{}-{id}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct ClusteredMock {
    node_id: &'static str,
}

impl quorix_http::cluster_service::ClusterService for ClusteredMock {
    fn local_node_id(&self) -> quorix_common::NodeId {
        quorix_common::NodeId::new(self.node_id).expect("node id")
    }
    fn cluster_manager(&self) -> Option<quorix_common::NodeId> {
        None
    }
    fn is_clustered(&self) -> bool {
        true
    }
    fn node_http(
        &self,
        _node: &quorix_common::NodeId,
        _request: quorix_http::cluster_service::NodeHttpRequest,
    ) -> quorix_common::BoxFuture<'_, QuorixResult<quorix_http::cluster_service::NodeHttpResponse>>
    {
        Box::pin(std::future::ready(Err(
            quorix_common::QuorixError::IllegalState {
                reason: "unused in test".to_owned(),
            },
        )))
    }
}

struct CaptureHook {
    term: Arc<std::sync::atomic::AtomicU64>,
    captured: Arc<Mutex<Vec<ReplicatedOp>>>,
}

impl CaptureHook {
    fn new(term: u64) -> Self {
        Self {
            term: Arc::new(std::sync::atomic::AtomicU64::new(term)),
            captured: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn set_term(&self, term: u64) {
        self.term.store(term, Ordering::Release);
    }

    fn drain(&self) -> Vec<ReplicatedOp> {
        std::mem::take(&mut *self.captured.lock().unwrap_or_else(|p| p.into_inner()))
    }
}

impl ReplicationHook for CaptureHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait_for_active_shards: Option<&str>,
    ) -> QuorixResult<quorix_http::replication::WritePermit> {
        Ok(quorix_http::replication::WritePermit {
            term: self.term.load(Ordering::Acquire),
            guard: Box::new(()),
        })
    }

    fn replicate(&self, batch: OpBatch) -> QuorixResult<ShardAck> {
        self.captured
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend(batch.ops);
        Ok(ShardAck::single())
    }
}

struct NodeDisk {
    dir: TempDir,
    node_id: IndexUuid,
    label: &'static str,
    wal_segment_bytes: u64,
}

impl NodeDisk {
    fn new(tag: &str, node_id: IndexUuid, label: &'static str) -> Self {
        Self::with_wal_segment_bytes(tag, node_id, label, DEFAULT_WAL_SEGMENT_BYTES)
    }

    fn with_wal_segment_bytes(
        tag: &str,
        node_id: IndexUuid,
        label: &'static str,
        wal_segment_bytes: u64,
    ) -> Self {
        Self {
            dir: TempDir::new(tag),
            node_id,
            label,
            wal_segment_bytes,
        }
    }

    fn data_dir(&self) -> PathBuf {
        self.dir.path().join("data")
    }

    fn meta_path(&self) -> PathBuf {
        self.dir.path().join("meta.wal")
    }

    fn open_persistence(&self) -> Arc<DiskNodePersistence> {
        let data = self.data_dir();
        std::fs::create_dir_all(&data).expect("data dir");
        let io = Arc::new(quorix_storage::NativeStorageIo::default_new().expect("native io"));
        Arc::new(DiskNodePersistence::new(
            io,
            quorix_storage::AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![data],
            self.wal_segment_bytes,
        ))
    }

    fn open_engine(
        &self,
        persistence: &Arc<DiskNodePersistence>,
    ) -> (Arc<LocalWalMetadataStore>, Arc<SingleNodeEngine>) {
        let meta = self.meta_path();
        let store = Arc::new(
            LocalWalMetadataStore::open(&meta, self.node_id, self.label).expect("meta store"),
        );
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            Arc::clone(&store),
            pools,
            DEFAULT_INDEXING_BUFFER_BYTES,
            Some(Arc::clone(persistence) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        engine.set_cluster(Arc::new(ClusteredMock {
            node_id: self.label,
        }));
        (store, engine)
    }

    /// Reopens the node and recovers `key` using the real `DiskNodePersistence` recovery path.
    fn reopen_with_recovery(
        &self,
        key: ShardKey,
        complete_holes: bool,
        hook: Option<Arc<dyn ReplicationHook>>,
    ) -> (Arc<DiskNodePersistence>, Arc<SingleNodeEngine>) {
        let persistence = self.open_persistence();
        let (_store, engine) = self.open_engine(&persistence);
        if let Some(hook) = hook {
            engine.set_replication_hook(hook).expect("set hook");
        }
        let rec = persistence.recover_index(INDEX_NAME, key).expect("recover");
        engine
            .restore_unit_from_storage(&rec.name, key, rec.segment_paths, rec.live_docs, |path| {
                persistence.open_qseg_mmap(path)
            })
            .expect("restore unit");
        engine
            .finish_unit_recovery(
                &rec.name,
                key.shard,
                rec.committed_max_seq_no,
                rec.primary_term,
                rec.global_checkpoint,
                rec.wal_records,
                complete_holes,
            )
            .expect("finish unit recovery");
        // Verify production on_disk path is active for live shards.
        assert!(
            persistence
                .segment_file_store(INDEX_NAME, key)
                .expect("file store check")
                .is_some(),
            "crash_model must exercise the production on_disk=true path"
        );
        (persistence, engine)
    }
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

fn assert_no_duplicates(
    engine: &SingleNodeEngine,
    seed: u64,
    context: &str,
) -> BTreeMap<String, Option<u64>> {
    let (total, by_id) = search_all(engine);
    let mut unique = BTreeMap::new();
    let mut total_hits = 0u64;
    for (id, copies) in by_id {
        total_hits += copies.len() as u64;
        assert_eq!(
            copies.len(),
            1,
            "seed={seed:#x} {context}: id [{id}] is live {} times: {copies:?}",
            copies.len()
        );
        unique.insert(id, copies[0].1);
    }
    assert_eq!(
        total, total_hits,
        "seed={seed:#x} {context}: total_hits ({total}) != returned hits ({total_hits})"
    );
    unique
}

fn assert_matches_model(
    engine: &SingleNodeEngine,
    model: &BTreeMap<String, (u64, u64, u64)>,
    all_ids: &BTreeSet<String>,
    seed: u64,
    context: &str,
) {
    let live = assert_no_duplicates(engine, seed, context);
    let expected_ids: BTreeSet<String> = model.keys().cloned().collect();
    let got_ids: BTreeSet<String> = live.keys().cloned().collect();
    assert_eq!(
        got_ids, expected_ids,
        "seed={seed:#x} {context}: live id set mismatch"
    );
    for id in all_ids {
        let rt = engine.get_doc(INDEX_NAME, id, true, false).expect("get rt");
        let nrt = engine
            .get_doc(INDEX_NAME, id, false, false)
            .expect("get nrt");
        match model.get(id) {
            Some(&(n, ver, seq)) => {
                assert_eq!(
                    live.get(id),
                    Some(&Some(n)),
                    "seed={seed:#x} {context}: search value mismatch id={id}"
                );
                let rt = rt.unwrap_or_else(|| {
                    panic!("seed={seed:#x} {context}: realtime doc missing id={id}")
                });
                let nrt = nrt.unwrap_or_else(|| {
                    panic!("seed={seed:#x} {context}: non-realtime doc missing id={id}")
                });
                assert_eq!(
                    (rt.version, rt.seq_no),
                    (ver, seq as i64),
                    "seed={seed:#x} {context}: rt metadata mismatch id={id}"
                );
                assert_eq!(
                    (nrt.version, nrt.seq_no),
                    (ver, seq as i64),
                    "seed={seed:#x} {context}: nrt metadata mismatch id={id}"
                );
            }
            None => {
                assert!(
                    rt.is_none(),
                    "seed={seed:#x} {context}: deleted doc resurrected (rt) id={id}"
                );
                assert!(
                    nrt.is_none(),
                    "seed={seed:#x} {context}: deleted doc resurrected (nrt) id={id}"
                );
            }
        }
    }
}

/// Stops background merge threads before dropping `persistence` so a simulated in-process
/// crash never has an old engine's thread racing against the reopened engine's `recover_index`
/// on the same directory (a real `SIGKILL` terminates those threads immediately).
fn crash_engine(engine: Arc<SingleNodeEngine>, persistence: Arc<DiskNodePersistence>) {
    engine.stop_merges();
    drop(engine);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while Arc::strong_count(&persistence) > 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "background merge thread did not release DiskNodePersistence after stop_merges"
        );
        std::thread::yield_now();
    }
    drop(persistence);
}

fn append_torn_wal_tail(persistence: &DiskNodePersistence, key: ShardKey, extra_bytes: usize) {
    let wal_dir = persistence.shard_dir_for(INDEX_NAME, key).join("wal");
    let Ok(entries) = std::fs::read_dir(&wal_dir) else {
        return;
    };
    let mut wal_files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("qwal"))
        .collect();
    wal_files.sort();
    let Some(last) = wal_files.last() else {
        return;
    };
    let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(last) else {
        return;
    };
    let garbage = vec![0xA5u8; extra_bytes.max(1)];
    let _ = f.write_all(&garbage);
    let _ = f.sync_data();
}

fn apply_model(model: &mut BTreeMap<String, (u64, u64, u64)>, op: &ReplicatedOp) {
    match &op.kind {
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
    }
}

/// Copies committed files from `src` to `dst` using the real `pin_commit` -> `begin_recovery` ->
/// `write` -> `seal` -> `install_recovered` path, then reopens `dst` and replays ops above the
/// committed sequence number.
fn recover_copy_from_peer(
    src_engine: &SingleNodeEngine,
    dst_disk: &NodeDisk,
    key: ShardKey,
    hook: Arc<dyn ReplicationHook>,
) -> (Arc<DiskNodePersistence>, Arc<SingleNodeEngine>) {
    let source = src_engine
        .open_recovery_source_of(key)
        .expect("open recovery source");
    let committed = source.committed_seq_no;
    let files = source.files.clone();
    let commit_bytes = source.commit.clone();

    let dst_persistence = dst_disk.open_persistence();
    let mut store = dst_persistence
        .begin_recovery(INDEX_NAME, key)
        .expect("begin recovery");
    for file in &files {
        let mut offset = 0u64;
        while offset < file.len {
            let chunk = source
                .read(&file.name, offset, 1024 * 1024)
                .expect("read recovery chunk");
            if chunk.is_empty() {
                break;
            }
            store
                .write(&file.name, offset, &chunk)
                .expect("write chunk");
            offset += chunk.len() as u64;
        }
    }
    store.seal(&commit_bytes, &files).expect("seal recovery");
    drop(source);

    let rec = dst_persistence
        .install_recovered(INDEX_NAME, key)
        .expect("install recovered");
    drop(store);
    let (_meta, dst_engine) = dst_disk.open_engine(&dst_persistence);
    dst_engine.set_replication_hook(hook).expect("set hook");
    dst_engine
        .restore_unit_from_storage(&rec.name, key, rec.segment_paths, rec.live_docs, |path| {
            dst_persistence.open_qseg_mmap(path)
        })
        .expect("restore recovered unit");
    dst_engine
        .finish_unit_recovery(
            &rec.name,
            key.shard,
            rec.committed_max_seq_no,
            rec.primary_term,
            rec.global_checkpoint,
            rec.wal_records,
            false,
        )
        .expect("finish recovered unit");

    let ops = src_engine
        .ops_above_of(key, committed)
        .expect("ops above committed");
    if !ops.is_empty() {
        let term = ops.iter().map(|op| op.primary_term).max().unwrap_or(1);
        dst_engine
            .apply_replicated_ops(&key.uuid, term, ops, true)
            .expect("apply recovery ops");
    }
    (dst_persistence, dst_engine)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_copy_disk_persistence_crash_model() {
    let seed = parse_seed();
    let steps = parse_steps(120);
    let mut rng = Lcg(seed);
    let disk = NodeDisk::new("single", IndexUuid::from_bytes([0x71; 16]), "node-a");

    let mut persistence = disk.open_persistence();
    let (_store, mut engine) = disk.open_engine(&persistence);
    let mut uuid = engine
        .create_index(INDEX_NAME, MAPPING)
        .expect("create index")
        .uuid;
    let mut key = ShardKey::whole(uuid);
    assert!(
        persistence
            .segment_file_store(INDEX_NAME, key)
            .expect("file store")
            .is_some(),
        "seed={seed:#x}: single copy must run on_disk=true"
    );

    let mut model: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();
    let mut versions: BTreeMap<String, u64> = BTreeMap::new();
    let mut all_ids: BTreeSet<String> = BTreeSet::new();
    let mut all_ops: BTreeMap<u64, ReplicatedOp> = BTreeMap::new();
    let mut held_back: BTreeMap<u64, ReplicatedOp> = BTreeMap::new();
    let mut next_seq = 0u64;
    let mut term = 1u64;

    let flush_held = |engine: &SingleNodeEngine,
                      uuid: &IndexUuid,
                      held_back: &mut BTreeMap<u64, ReplicatedOp>| {
        if held_back.is_empty() {
            return;
        }
        let ops: Vec<ReplicatedOp> = std::mem::take(held_back).into_values().collect();
        let t = ops.iter().map(|op| op.primary_term).max().unwrap_or(1);
        engine
            .apply_replicated_ops(uuid, t, ops, true)
            .expect("flush held ops");
    };

    for step in 0..steps {
        match rng.next(11) {
            0..=5 => {
                let batch_len = 1 + rng.next(4);
                let mut batch = Vec::new();
                for _ in 0..batch_len {
                    let id = format!("k{}", rng.next(16));
                    all_ids.insert(id.clone());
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
                    .forcemerge_indices(&[INDEX_NAME.to_owned()], Some(1), false, rng.next(2) == 0)
                    .expect("forcemerge");
            }
            9 => {
                // Deliver held-back ops, crash without close (optionally with torn WAL tail),
                // reopen via DiskNodePersistence, and verify full parity against model.
                flush_held(&engine, &uuid, &mut held_back);
                for op in all_ops.values() {
                    apply_model(&mut model, op);
                }
                let cut_tail = rng.next(3) == 0;
                engine.stop_merges();
                drop(engine);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while Arc::strong_count(&persistence) > 1 {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "seed={seed:#x}: background merge thread held persistence"
                    );
                    std::thread::yield_now();
                }
                if cut_tail {
                    append_torn_wal_tail(&persistence, key, 1 + rng.next(16) as usize);
                }
                drop(persistence);

                let (p, e) = disk.reopen_with_recovery(key, false, None);
                persistence = p;
                engine = e;
                uuid = engine.get_index_metadata(INDEX_NAME).expect("meta").uuid;
                key = ShardKey::whole(uuid);
                engine.refresh_index(INDEX_NAME).expect("refresh");
                assert_matches_model(
                    &engine,
                    &model,
                    &all_ids,
                    seed,
                    &format!("crash step={step} torn_tail={cut_tail}"),
                );
                term += 1;
            }
            _ => {
                // Crash while holes are open, reopen, then deliver held-back ops.
                crash_engine(engine, persistence);
                let (p, e) = disk.reopen_with_recovery(key, false, None);
                persistence = p;
                engine = e;
                uuid = engine.get_index_metadata(INDEX_NAME).expect("meta").uuid;
                key = ShardKey::whole(uuid);
                flush_held(&engine, &uuid, &mut held_back);
                for op in all_ops.values() {
                    apply_model(&mut model, op);
                }
                engine.refresh_index(INDEX_NAME).expect("refresh");
                assert_matches_model(
                    &engine,
                    &model,
                    &all_ids,
                    seed,
                    &format!("hole crash step={step}"),
                );
                term += 1;
            }
        }
    }

    flush_held(&engine, &uuid, &mut held_back);
    for op in all_ops.values() {
        apply_model(&mut model, op);
    }
    engine.flush_index(INDEX_NAME).expect("final flush");
    crash_engine(engine, persistence);
    let (final_p, final_engine) = disk.reopen_with_recovery(key, false, None);
    final_engine
        .refresh_index(INDEX_NAME)
        .expect("final refresh");
    assert_matches_model(&final_engine, &model, &all_ids, seed, "final");
    // Stop background merges before `TempDir` removes the shard directory on drop.
    crash_engine(final_engine, final_p);
}

struct StagedDelBatch {
    index: String,
    key: ShardKey,
    live_docs: Vec<Arc<quorix_index::LiveDocs>>,
}

struct FaultState {
    rng: Lcg,
    enabled: bool,
    staged: Vec<StagedDelBatch>,
    del_faults: u64,
    before_commit_faults: u64,
    fsync_faults: u64,
}

/// Wraps [`DiskNodePersistence`] to inject random `.del` write, `BeforeCommit` (dropping staged
/// `.del` references just like `discard_staged_del_refs`), and `VisibleNotDurable` (`fsync_dir`)
/// failures during `single_copy_disk_persistence_fault_injection_crash_model`.
struct FaultingDiskPersistence {
    inner: Arc<DiskNodePersistence>,
    state: Mutex<FaultState>,
}

impl FaultingDiskPersistence {
    fn new(inner: Arc<DiskNodePersistence>, seed: u64) -> Arc<Self> {
        Arc::new(Self {
            inner,
            state: Mutex::new(FaultState {
                rng: Lcg(seed ^ 0x5EED_FA17_1234_5678),
                enabled: true,
                staged: Vec::new(),
                del_faults: 0,
                before_commit_faults: 0,
                fsync_faults: 0,
            }),
        })
    }

    fn set_enabled(&self, enabled: bool) {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).enabled = enabled;
    }

    fn counts(&self) -> (u64, u64, u64) {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        (st.del_faults, st.before_commit_faults, st.fsync_faults)
    }

    fn flush_staged(&self) -> QuorixResult<()> {
        let batches = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut st.staged)
        };
        for batch in batches {
            self.inner
                .persist_live_docs(&batch.index, batch.key, &batch.live_docs)?;
        }
        Ok(())
    }

    fn maybe_before_commit_fault(&self) -> QuorixResult<()> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.enabled && st.rng.next(6) == 0 {
            // Drop deferred `.del` batches just like `DiskNodePersistence::discard_staged_del_refs`.
            st.staged.clear();
            st.before_commit_faults += 1;
            return Err(quorix_common::QuorixError::Io {
                reason: "injected crash_model before_commit fault".to_owned(),
                caused_by: None,
            });
        }
        Ok(())
    }

    fn maybe_fsync_fault(&self, outcome: quorix_http::CommitOutcome) -> quorix_http::CommitOutcome {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if matches!(outcome, quorix_http::CommitOutcome::Committed)
            && st.enabled
            && st.rng.next(6) == 0
        {
            st.fsync_faults += 1;
            return quorix_http::CommitOutcome::VisibleNotDurable(quorix_common::QuorixError::Io {
                reason: "injected crash_model fsync fault".to_owned(),
                caused_by: None,
            });
        }
        outcome
    }
}

impl NodePersistence for FaultingDiskPersistence {
    fn has_local_data(&self, index: &str, key: ShardKey) -> bool {
        self.inner.has_local_data(index, key)
    }

    fn on_index_created(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        self.inner.on_index_created(index, key)
    }

    fn on_index_deleted(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .staged
            .clear();
        self.inner.on_index_deleted(index, key)
    }

    fn on_wal_record(
        &self,
        index: &str,
        key: ShardKey,
        op: &quorix_http::WalOp<'_>,
    ) -> QuorixResult<()> {
        self.inner.on_wal_record(index, key, op)
    }

    fn on_wal_records_batch(
        &self,
        index: &str,
        key: ShardKey,
        primary_term: u64,
        records: Vec<quorix_http::WalBatchEntry>,
    ) -> QuorixResult<()> {
        self.inner
            .on_wal_records_batch(index, key, primary_term, records)
    }

    fn on_wal_records_batches(
        &self,
        batches: Vec<quorix_http::ShardWalBatch>,
    ) -> BTreeMap<ShardKey, quorix_common::QuorixError> {
        self.inner.on_wal_records_batches(batches)
    }

    fn on_checkpoints(
        &self,
        index: &str,
        key: ShardKey,
        primary_term: u64,
        global_checkpoint: Option<i64>,
    ) -> QuorixResult<()> {
        self.inner
            .on_checkpoints(index, key, primary_term, global_checkpoint)
    }

    fn on_segment_flushed(
        &self,
        index: &str,
        key: ShardKey,
        ulid: quorix_common::SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(quorix_common::SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_segments_flushed_with_outcome(
            index,
            key,
            &[(ulid, doc_count, qseg_bytes, file_xxh3_128)],
            active_segments,
            max_seq_no,
            primary_term,
        )?
        .into_result()
    }

    fn on_segments_flushed_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        segs: &[(quorix_common::SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(quorix_common::SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<quorix_http::CommitOutcome> {
        self.maybe_before_commit_fault()?;
        self.flush_staged()?;
        let outcome = self.inner.on_segments_flushed_with_outcome(
            index,
            key,
            segs,
            active_segments,
            max_seq_no,
            primary_term,
        )?;
        Ok(self.maybe_fsync_fault(outcome))
    }

    fn open_segment_mmap(
        &self,
        index: &str,
        key: ShardKey,
        ulid: quorix_common::SegmentUlid,
    ) -> QuorixResult<Option<Arc<quorix_index::qseg::QsegReader>>> {
        self.inner.open_segment_mmap(index, key, ulid)
    }

    fn segment_file_store(
        &self,
        index: &str,
        key: ShardKey,
    ) -> QuorixResult<Option<Arc<dyn quorix_http::SegmentFileStore>>> {
        self.inner.segment_file_store(index, key)
    }

    fn on_segments_replaced_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        active_segments: &[(quorix_common::SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<quorix_http::CommitOutcome> {
        self.maybe_before_commit_fault()?;
        self.flush_staged()?;
        let outcome = self.inner.on_segments_replaced_with_outcome(
            index,
            key,
            active_segments,
            max_seq_no,
            primary_term,
        )?;
        Ok(self.maybe_fsync_fault(outcome))
    }

    fn on_segments_merged_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        active_segments: &[(quorix_common::SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<quorix_http::CommitOutcome> {
        self.maybe_before_commit_fault()?;
        self.flush_staged()?;
        let outcome = self.inner.on_segments_merged_with_outcome(
            index,
            key,
            active_segments,
            primary_term,
        )?;
        Ok(self.maybe_fsync_fault(outcome))
    }

    fn on_merged_segment_flushed_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        ulid: quorix_common::SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(quorix_common::SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<quorix_http::CommitOutcome> {
        self.maybe_before_commit_fault()?;
        self.flush_staged()?;
        let outcome = self.inner.on_merged_segment_flushed_with_outcome(
            index,
            key,
            ulid,
            doc_count,
            qseg_bytes,
            file_xxh3_128,
            active_segments,
            primary_term,
        )?;
        Ok(self.maybe_fsync_fault(outcome))
    }

    fn persists_live_docs(&self) -> bool {
        self.inner.persists_live_docs()
    }

    fn persist_live_docs(
        &self,
        index: &str,
        key: ShardKey,
        live_docs: &[Arc<quorix_index::LiveDocs>],
    ) -> QuorixResult<()> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.enabled && st.rng.next(6) == 0 {
            st.del_faults += 1;
            return Err(quorix_common::QuorixError::Io {
                reason: "injected crash_model del fault".to_owned(),
                caused_by: None,
            });
        }
        st.staged.push(StagedDelBatch {
            index: index.to_owned(),
            key,
            live_docs: live_docs.to_vec(),
        });
        Ok(())
    }

    fn shard_handle_epoch(&self, key: ShardKey) -> Option<u64> {
        self.inner.shard_handle_epoch(key)
    }

    fn on_segments_flushed_for_epoch(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: Option<u64>,
        segs: &[(quorix_common::SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(quorix_common::SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<quorix_http::CommitOutcome> {
        self.maybe_before_commit_fault()?;
        self.flush_staged()?;
        let outcome = self.inner.on_segments_flushed_for_epoch(
            index,
            key,
            expected_epoch,
            segs,
            active_segments,
            max_seq_no,
            primary_term,
        )?;
        Ok(self.maybe_fsync_fault(outcome))
    }

    fn on_segments_replaced_for_epoch(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: Option<u64>,
        active_segments: &[(quorix_common::SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<quorix_http::CommitOutcome> {
        self.maybe_before_commit_fault()?;
        self.flush_staged()?;
        let outcome = self.inner.on_segments_replaced_for_epoch(
            index,
            key,
            expected_epoch,
            active_segments,
            max_seq_no,
            primary_term,
        )?;
        Ok(self.maybe_fsync_fault(outcome))
    }

    fn on_segments_merged_for_epoch(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: Option<u64>,
        active_segments: &[(quorix_common::SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<quorix_http::CommitOutcome> {
        self.maybe_before_commit_fault()?;
        self.flush_staged()?;
        let outcome = self.inner.on_segments_merged_for_epoch(
            index,
            key,
            expected_epoch,
            active_segments,
            primary_term,
        )?;
        Ok(self.maybe_fsync_fault(outcome))
    }

    fn on_merged_segment_flushed_for_epoch(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: Option<u64>,
        ulid: quorix_common::SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(quorix_common::SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<quorix_http::CommitOutcome> {
        self.maybe_before_commit_fault()?;
        self.flush_staged()?;
        let outcome = self.inner.on_merged_segment_flushed_for_epoch(
            index,
            key,
            expected_epoch,
            ulid,
            doc_count,
            qseg_bytes,
            file_xxh3_128,
            active_segments,
            primary_term,
        )?;
        Ok(self.maybe_fsync_fault(outcome))
    }

    fn persist_live_docs_for_epoch(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: Option<u64>,
        live_docs: &[Arc<quorix_index::LiveDocs>],
    ) -> QuorixResult<()> {
        if let Some(expected) = expected_epoch
            && self.inner.shard_handle_epoch(key) != Some(expected)
        {
            return Err(quorix_common::QuorixError::ServiceUnavailable {
                reason: format!(
                    "shard [{index}][{}] persistence handle changed before staging live docs",
                    key.shard
                ),
            });
        }
        self.persist_live_docs(index, key, live_docs)
    }

    fn on_segments_retired(
        &self,
        index: &str,
        key: ShardKey,
        ulids: &[quorix_common::SegmentUlid],
    ) -> QuorixResult<()> {
        self.inner.on_segments_retired(index, key, ulids)
    }
}

fn is_injected_fault<T>(res: &QuorixResult<T>) -> bool {
    matches!(res, Err(err) if err.to_string().contains("injected crash_model"))
}

fn crash_faulting_engine(engine: Arc<SingleNodeEngine>, wrapper: Arc<FaultingDiskPersistence>) {
    wrapper.set_enabled(false);
    engine.stop_merges();
    drop(engine);
    let inner = Arc::clone(&wrapper.inner);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while Arc::strong_count(&wrapper) > 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "background merge thread did not release FaultingDiskPersistence after stop_merges"
        );
        std::thread::yield_now();
    }
    drop(wrapper);
    while Arc::strong_count(&inner) > 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "background merge thread did not release DiskNodePersistence after stop_merges"
        );
        std::thread::yield_now();
    }
    drop(inner);
}

fn reopen_faulting(
    disk: &NodeDisk,
    key: ShardKey,
    seed: u64,
) -> (Arc<FaultingDiskPersistence>, Arc<SingleNodeEngine>) {
    let raw = disk.open_persistence();
    let wrapper = FaultingDiskPersistence::new(Arc::clone(&raw), seed);
    wrapper.set_enabled(false);
    let (_store, engine) = {
        let meta = disk.meta_path();
        let store = Arc::new(
            LocalWalMetadataStore::open(&meta, disk.node_id, disk.label).expect("meta store"),
        );
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            Arc::clone(&store),
            pools,
            DEFAULT_INDEXING_BUFFER_BYTES,
            Some(Arc::clone(&wrapper) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        engine.set_cluster(Arc::new(ClusteredMock {
            node_id: disk.label,
        }));
        (store, engine)
    };
    let rec = raw.recover_index(INDEX_NAME, key).expect("recover");
    engine
        .restore_unit_from_storage(&rec.name, key, rec.segment_paths, rec.live_docs, |path| {
            raw.open_qseg_mmap(path)
        })
        .expect("restore unit");
    engine
        .finish_unit_recovery(
            &rec.name,
            key.shard,
            rec.committed_max_seq_no,
            rec.primary_term,
            rec.global_checkpoint,
            rec.wal_records,
            false,
        )
        .expect("finish unit recovery");
    wrapper.set_enabled(true);
    (wrapper, engine)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_copy_disk_persistence_fault_injection_crash_model() {
    let seed = parse_seed();
    let steps = parse_steps(120);
    let mut rng = Lcg(seed);
    let disk = NodeDisk::new("single-fault", IndexUuid::from_bytes([0x73; 16]), "node-a");

    let raw = disk.open_persistence();
    let mut wrapper = FaultingDiskPersistence::new(Arc::clone(&raw), seed);
    let (_store, mut engine) = {
        let meta = disk.meta_path();
        let store = Arc::new(
            LocalWalMetadataStore::open(&meta, disk.node_id, disk.label).expect("meta store"),
        );
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            Arc::clone(&store),
            pools,
            DEFAULT_INDEXING_BUFFER_BYTES,
            Some(Arc::clone(&wrapper) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        engine.set_cluster(Arc::new(ClusteredMock {
            node_id: disk.label,
        }));
        (store, engine)
    };
    drop(raw);
    let mut uuid = engine
        .create_index(INDEX_NAME, MAPPING)
        .expect("create index")
        .uuid;
    let mut key = ShardKey::whole(uuid);

    let mut model: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();
    let mut versions: BTreeMap<String, u64> = BTreeMap::new();
    let mut all_ids: BTreeSet<String> = BTreeSet::new();
    let mut all_ops: BTreeMap<u64, ReplicatedOp> = BTreeMap::new();
    let mut held_back: BTreeMap<u64, ReplicatedOp> = BTreeMap::new();
    let mut next_seq = 0u64;
    let mut term = 1u64;
    let mut total_del_faults = 0u64;
    let mut total_bc_faults = 0u64;
    let mut total_fsync_faults = 0u64;

    let flush_held = |engine: &SingleNodeEngine,
                      wrapper: &FaultingDiskPersistence,
                      uuid: &IndexUuid,
                      held_back: &mut BTreeMap<u64, ReplicatedOp>| {
        if held_back.is_empty() {
            return;
        }
        wrapper.set_enabled(false);
        let ops: Vec<ReplicatedOp> = std::mem::take(held_back).into_values().collect();
        let t = ops.iter().map(|op| op.primary_term).max().unwrap_or(1);
        engine
            .apply_replicated_ops(uuid, t, ops, true)
            .expect("flush held ops");
        wrapper.set_enabled(true);
    };

    for step in 0..steps {
        match rng.next(11) {
            0..=5 => {
                let batch_len = 1 + rng.next(4);
                let mut batch = Vec::new();
                for _ in 0..batch_len {
                    let id = format!("k{}", rng.next(16));
                    all_ids.insert(id.clone());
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
                    if rng.next(4) == 0 {
                        held_back.insert(seq, op);
                    } else {
                        batch.push(op);
                    }
                }
                if !batch.is_empty() {
                    let res = engine.apply_replicated_ops(&uuid, term, batch, rng.next(2) == 0);
                    if !is_injected_fault(&res) {
                        res.expect("apply batch");
                    }
                }
            }
            6 => {
                let res = engine.refresh_index(INDEX_NAME);
                if !is_injected_fault(&res) {
                    res.expect("refresh");
                }
            }
            7 => {
                let res = engine.flush_index(INDEX_NAME);
                if !is_injected_fault(&res) {
                    res.expect("flush");
                }
            }
            8 => {
                let res = engine.forcemerge_indices(
                    &[INDEX_NAME.to_owned()],
                    Some(1),
                    false,
                    rng.next(2) == 0,
                );
                if !is_injected_fault(&res) {
                    res.expect("forcemerge");
                }
            }
            9 => {
                flush_held(&engine, &wrapper, &uuid, &mut held_back);
                for op in all_ops.values() {
                    apply_model(&mut model, op);
                }
                let (d, b, f) = wrapper.counts();
                total_del_faults += d;
                total_bc_faults += b;
                total_fsync_faults += f;
                crash_faulting_engine(engine, wrapper);

                let (w, e) = reopen_faulting(&disk, key, seed.wrapping_add(step + 1));
                wrapper = w;
                engine = e;
                uuid = engine.get_index_metadata(INDEX_NAME).expect("meta").uuid;
                key = ShardKey::whole(uuid);
                wrapper.set_enabled(false);
                engine.refresh_index(INDEX_NAME).expect("refresh");
                assert_matches_model(
                    &engine,
                    &model,
                    &all_ids,
                    seed,
                    &format!("fault crash step={step}"),
                );
                wrapper.set_enabled(true);
                term += 1;
            }
            _ => {
                let (d, b, f) = wrapper.counts();
                total_del_faults += d;
                total_bc_faults += b;
                total_fsync_faults += f;
                crash_faulting_engine(engine, wrapper);

                let (w, e) = reopen_faulting(&disk, key, seed.wrapping_add(step + 1));
                wrapper = w;
                engine = e;
                uuid = engine.get_index_metadata(INDEX_NAME).expect("meta").uuid;
                key = ShardKey::whole(uuid);
                flush_held(&engine, &wrapper, &uuid, &mut held_back);
                for op in all_ops.values() {
                    apply_model(&mut model, op);
                }
                wrapper.set_enabled(false);
                engine.refresh_index(INDEX_NAME).expect("refresh");
                assert_matches_model(
                    &engine,
                    &model,
                    &all_ids,
                    seed,
                    &format!("fault hole crash step={step}"),
                );
                wrapper.set_enabled(true);
                term += 1;
            }
        }
    }

    flush_held(&engine, &wrapper, &uuid, &mut held_back);
    for op in all_ops.values() {
        apply_model(&mut model, op);
    }
    wrapper.set_enabled(false);
    engine.flush_index(INDEX_NAME).expect("final flush");
    let (d, b, f) = wrapper.counts();
    total_del_faults += d;
    total_bc_faults += b;
    total_fsync_faults += f;
    crash_faulting_engine(engine, wrapper);
    let (final_p, final_engine) = disk.reopen_with_recovery(key, false, None);
    final_engine
        .refresh_index(INDEX_NAME)
        .expect("final refresh");
    assert_matches_model(&final_engine, &model, &all_ids, seed, "fault final");
    crash_engine(final_engine, final_p);
    eprintln!(
        "fault_counts seed={seed:#x} del={total_del_faults} before_commit={total_bc_faults} fsync={total_fsync_faults}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_copy_disk_persistence_crash_and_resync_model() {
    let seed = parse_seed();
    let steps = parse_steps(80);
    let mut rng = Lcg(seed);

    let disk_a = NodeDisk::with_wal_segment_bytes(
        "two-a",
        IndexUuid::from_bytes([0x81; 16]),
        "node-a",
        16 * 1024,
    );
    let disk_b = NodeDisk::with_wal_segment_bytes(
        "two-b",
        IndexUuid::from_bytes([0x82; 16]),
        "node-b",
        16 * 1024,
    );

    let mut term = 1u64;
    let hook_a = Arc::new(CaptureHook::new(term));
    let hook_b = Arc::new(CaptureHook::new(term));

    let mut pers_a = disk_a.open_persistence();
    let (store_a, mut eng_a) = disk_a.open_engine(&pers_a);
    eng_a
        .set_replication_hook(Arc::clone(&hook_a) as Arc<dyn ReplicationHook>)
        .expect("hook a");
    let meta = eng_a
        .create_index(INDEX_NAME, MAPPING)
        .expect("create index a");
    let uuid = meta.uuid;
    let key = ShardKey::whole(uuid);

    let mut pers_b = disk_b.open_persistence();
    let (store_b, mut eng_b) = disk_b.open_engine(&pers_b);
    eng_b
        .set_replication_hook(Arc::clone(&hook_b) as Arc<dyn ReplicationHook>)
        .expect("hook b");
    store_b
        .apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid,
            name: meta.name.clone(),
            settings: meta.settings.clone(),
            mapping: meta.mapping.clone(),
            shards: meta.shards.to_vec(),
            primary_terms: Vec::new(),
        })
        .expect("create index b");
    eng_b.apply_cluster_state().expect("apply state b");
    drop(store_a);
    drop(store_b);

    assert!(
        pers_a
            .segment_file_store(INDEX_NAME, key)
            .expect("fs a")
            .is_some()
            && pers_b
                .segment_file_store(INDEX_NAME, key)
                .expect("fs b")
                .is_some(),
        "seed={seed:#x}: both copies must run on_disk=true"
    );

    let mut primary_is_a = true;
    let mut in_flight: Vec<ReplicatedOp> = Vec::new();
    let mut model: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();
    let mut all_ids: BTreeSet<String> = BTreeSet::new();
    let mut next_val = 1u64;

    let deliver_in_flight = |rng: &mut Lcg,
                             eng_replica: &SingleNodeEngine,
                             in_flight: &mut Vec<ReplicatedOp>,
                             all: bool| {
        if in_flight.is_empty() {
            return;
        }
        let take_ops: Vec<ReplicatedOp> = if all {
            std::mem::take(in_flight)
        } else {
            let idx = rng.next(in_flight.len() as u64) as usize;
            vec![in_flight.remove(idx)]
        };
        let t = take_ops.iter().map(|op| op.primary_term).max().unwrap_or(1);
        eng_replica
            .apply_replicated_ops(&uuid, t, take_ops, rng.next(2) == 0)
            .expect("deliver replica ops");
    };

    for step in 0..steps {
        let (eng_p, pers_p, hook_p, eng_r, _pers_r, _disk_r) = if primary_is_a {
            (&eng_a, &pers_a, &hook_a, &eng_b, &pers_b, &disk_b)
        } else {
            (&eng_b, &pers_b, &hook_b, &eng_a, &pers_a, &disk_a)
        };

        match rng.next(13) {
            0..=4 => {
                // Real primary write path: index/update/delete; ops captured via ReplicationHook.
                let id = format!("d{}", rng.next(16));
                all_ids.insert(id.clone());
                if rng.next(5) == 0 {
                    let out = eng_p
                        .delete_doc(INDEX_NAME, &id, &WriteOptions::default())
                        .expect("delete doc");
                    if out.result == quorix_http::WriteResult::Deleted {
                        model.remove(&id);
                    }
                } else {
                    let val = next_val;
                    next_val += 1;
                    let out = eng_p
                        .index_doc(
                            INDEX_NAME,
                            Some(&id),
                            format!(r#"{{"n":{val}}}"#).as_bytes(),
                            &WriteOptions::default(),
                        )
                        .expect("index doc");
                    model.insert(id, (val, out.version, out.seq_no as u64));
                }
                let captured = hook_p.drain();
                in_flight.extend(captured);
                // Sometimes replicate immediately, sometimes hold back to create gaps/lag.
                if rng.next(2) == 0 {
                    let all = rng.next(2) == 0;
                    deliver_in_flight(&mut rng, eng_r, &mut in_flight, all);
                }
            }
            5 => {
                deliver_in_flight(&mut rng, eng_r, &mut in_flight, false);
            }
            6 => {
                if rng.next(2) == 0 {
                    eng_p.refresh_index(INDEX_NAME).expect("refresh p");
                } else {
                    eng_r.refresh_index(INDEX_NAME).expect("refresh r");
                }
            }
            7 => {
                if rng.next(2) == 0 {
                    eng_p.flush_index(INDEX_NAME).expect("flush p");
                } else {
                    eng_r.flush_index(INDEX_NAME).expect("flush r");
                }
            }
            8 => {
                // Merge (flush = false) on either copy.
                let target = if rng.next(2) == 0 { eng_p } else { eng_r };
                target
                    .forcemerge_indices(&[INDEX_NAME.to_owned()], Some(1), false, false)
                    .expect("forcemerge");
            }
            9 => {
                // Advance global checkpoint like checkpoint_sync when both copies are in sync.
                if in_flight.is_empty() {
                    let p_cp = eng_p.checkpoints_of(key).expect("cp p");
                    let r_cp = eng_r.checkpoints_of(key).expect("cp r");
                    let g = p_cp.local.min(r_cp.local);
                    if g >= 0 {
                        let _ = eng_p.set_global_checkpoint_of(key, g);
                        let _ = eng_r.set_global_checkpoint_of(key, g);
                    }
                }
            }
            10 => {
                // Replica 0 -> 1 via real file recovery (pin_commit + copy + seal + install + ops).
                let _ = pers_p;
                if primary_is_a {
                    crash_engine(eng_b, pers_b);
                    in_flight.clear();
                    let (new_pb, new_eb) = recover_copy_from_peer(
                        &eng_a,
                        &disk_b,
                        key,
                        Arc::clone(&hook_b) as Arc<dyn ReplicationHook>,
                    );
                    pers_b = new_pb;
                    eng_b = new_eb;
                } else {
                    crash_engine(eng_a, pers_a);
                    in_flight.clear();
                    let (new_pa, new_ea) = recover_copy_from_peer(
                        &eng_b,
                        &disk_a,
                        key,
                        Arc::clone(&hook_a) as Arc<dyn ReplicationHook>,
                    );
                    pers_a = new_pa;
                    eng_a = new_ea;
                }
            }
            _ => {
                // Crash BOTH copies without close, reopen from disk, promote either copy,
                // resync as the cluster layer does, and assert full parity with each other & model.
                let cut_tail = rng.next(4) == 0;
                // Simulate the primary losing its unsynced tail while the replica already received
                // those operations (even when the replica saw a higher global checkpoint): record
                // the primary's WAL size before delivering the final batch to the replica, then
                // truncate the primary's WAL back to that size on crash.
                let primary_lost_tail = rng.next(3) == 0;
                let (prim_wal_dir, prim_wal_snap) = if primary_lost_tail {
                    let (prim_pers, eng_r) = if primary_is_a {
                        (&pers_a, &eng_b)
                    } else {
                        (&pers_b, &eng_a)
                    };
                    let wal_dir = prim_pers.shard_dir_for(INDEX_NAME, key).join("wal");
                    let mut snap = BTreeMap::new();
                    if let Ok(entries) = std::fs::read_dir(&wal_dir) {
                        for entry in entries.flatten() {
                            let path = entry.path();
                            if path.extension().and_then(|e| e.to_str()) == Some("qwal")
                                && let Ok(meta) = std::fs::metadata(&path)
                            {
                                snap.insert(path, meta.len());
                            }
                        }
                    }
                    if !in_flight.is_empty() {
                        deliver_in_flight(&mut rng, eng_r, &mut in_flight, true);
                        let r_cp_pre = eng_r.checkpoints_of(key).expect("r cp pre");
                        if r_cp_pre.local >= 0 {
                            let _ = eng_r.set_global_checkpoint_of(key, r_cp_pre.local);
                        }
                    }
                    (Some(wal_dir), snap)
                } else {
                    (None, BTreeMap::new())
                };
                let prim_was_a = primary_is_a;
                eng_a.stop_merges();
                eng_b.stop_merges();
                drop(eng_a);
                drop(eng_b);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while Arc::strong_count(&pers_a) > 1 || Arc::strong_count(&pers_b) > 1 {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "seed={seed:#x}: background merge thread held persistence"
                    );
                    std::thread::yield_now();
                }
                if let Some(wal_dir) = prim_wal_dir
                    && let Ok(entries) = std::fs::read_dir(&wal_dir)
                {
                    for entry in entries.flatten() {
                        let path = entry.path();
                        if path.extension().and_then(|e| e.to_str()) != Some("qwal") {
                            continue;
                        }
                        if let Some(&saved_len) = prim_wal_snap.get(&path) {
                            if let Ok(file) = std::fs::OpenOptions::new().write(true).open(&path) {
                                let _ = file.set_len(saved_len);
                            }
                        } else {
                            let _ = std::fs::remove_file(&path);
                        }
                    }
                }
                if cut_tail {
                    append_torn_wal_tail(
                        if prim_was_a { &pers_a } else { &pers_b },
                        key,
                        1 + rng.next(12) as usize,
                    );
                }
                drop(pers_a);
                drop(pers_b);
                // Any op that was never sent to the replica before the crash stays undelivered;
                // the promoted copy determines which unconfirmed ops survive (real model!).
                in_flight.clear();

                let (pa, ea) = disk_a.reopen_with_recovery(
                    key,
                    false,
                    Some(Arc::clone(&hook_a) as Arc<dyn ReplicationHook>),
                );
                let (pb, eb) = disk_b.reopen_with_recovery(
                    key,
                    false,
                    Some(Arc::clone(&hook_b) as Arc<dyn ReplicationHook>),
                );
                pers_a = pa;
                eng_a = ea;
                pers_b = pb;
                eng_b = eb;

                term += 1;
                hook_a.set_term(term);
                hook_b.set_term(term);
                primary_is_a = rng.next(2) == 0;

                let (new_p, new_r) = if primary_is_a {
                    (&eng_a, &eng_b)
                } else {
                    (&eng_b, &eng_a)
                };
                // Raise term on both and run the fixed cluster resync arithmetic: pull from the
                // new primary's OWN local checkpoint (never max global), raise `next_seq_no`
                // strictly above the peer's `max_seq_no`, `fill_gaps`, resend above `r.local`
                // with `resync: true`, and cap `promoted_checkpoint` at `primary_local`. On
                // `OpsNotRetained` when the peer is ahead, step aside instead of failing the peer.
                let p_cp = new_p.checkpoints_of(key).expect("p cp");
                let r_cp = new_r.checkpoints_of(key).expect("r cp");
                let started_from = start_checkpoint(p_cp.global, &[r_cp.global]);
                new_p.set_primary_term_of(key, term).expect("term p");
                new_r.set_primary_term_of(key, term).expect("term r");
                let mut need_file_recovery = false;
                let mut stepped_aside = false;
                if r_cp.max_seq_no > p_cp.local {
                    match new_r.ops_above_of(key, p_cp.local) {
                        Ok(pulled) if !pulled.is_empty() => {
                            new_p
                                .apply_replicated_ops_with_mode(key, term, pulled, true, true)
                                .expect("pull into primary");
                        }
                        Ok(_) => {}
                        Err(quorix_common::QuorixError::Replication {
                            fault: quorix_common::ReplicationFault::OpsNotRetained,
                            ..
                        }) => {
                            let peer_ahead = r_cp.local > p_cp.local
                                || r_cp.global > p_cp.local
                                || r_cp.max_seq_no > p_cp.max_seq_no;
                            if peer_ahead {
                                stepped_aside = true;
                            } else {
                                need_file_recovery = true;
                            }
                        }
                        Err(err) => panic!("seed={seed:#x} step={step}: pull failed: {err:?}"),
                    }
                }
                if stepped_aside {
                    // Swap roles so the ahead peer keeps its data and recovers this copy.
                    primary_is_a = !primary_is_a;
                    term += 1;
                    hook_a.set_term(term);
                    hook_b.set_term(term);
                    if primary_is_a {
                        crash_engine(eng_b, pers_b);
                        let (rp, re) = recover_copy_from_peer(
                            &eng_a,
                            &disk_b,
                            key,
                            Arc::clone(&hook_b) as Arc<dyn ReplicationHook>,
                        );
                        pers_b = rp;
                        eng_b = re;
                    } else {
                        crash_engine(eng_a, pers_a);
                        let (rp, re) = recover_copy_from_peer(
                            &eng_b,
                            &disk_a,
                            key,
                            Arc::clone(&hook_a) as Arc<dyn ReplicationHook>,
                        );
                        pers_a = rp;
                        eng_a = re;
                    }
                } else {
                    let fill_to = r_cp.max_seq_no;
                    let _ = new_p
                        .fill_gaps_through_of(key, term, fill_to)
                        .expect("fill gaps through peer max");
                    let p_cp2 = new_p.checkpoints_of(key).expect("p cp2");
                    let r_cp2 = new_r.checkpoints_of(key).expect("r cp2");
                    if !need_file_recovery {
                        match new_p.ops_above_of(key, r_cp2.local) {
                            Ok(resend) if !resend.is_empty() => {
                                new_r
                                    .apply_replicated_ops_with_mode(key, term, resend, true, true)
                                    .expect("resend to replica");
                            }
                            Ok(_) => {}
                            Err(quorix_common::QuorixError::Replication {
                                fault: quorix_common::ReplicationFault::OpsNotRetained,
                                ..
                            }) => {
                                need_file_recovery = true;
                            }
                            Err(err) => {
                                panic!("seed={seed:#x} step={step}: resend failed: {err:?}")
                            }
                        }
                    }
                    if need_file_recovery {
                        if primary_is_a {
                            crash_engine(eng_b, pers_b);
                            let (rp, re) = recover_copy_from_peer(
                                &eng_a,
                                &disk_b,
                                key,
                                Arc::clone(&hook_b) as Arc<dyn ReplicationHook>,
                            );
                            pers_b = rp;
                            eng_b = re;
                        } else {
                            crash_engine(eng_a, pers_a);
                            let (rp, re) = recover_copy_from_peer(
                                &eng_b,
                                &disk_a,
                                key,
                                Arc::clone(&hook_a) as Arc<dyn ReplicationHook>,
                            );
                            pers_a = rp;
                            eng_a = re;
                        }
                    } else {
                        let new_global = promoted_checkpoint(
                            started_from,
                            p_cp2.local,
                            &[new_r.checkpoints_of(key).expect("r cp3").local],
                        );
                        if new_global >= 0 {
                            let _ = new_p.set_global_checkpoint_of(key, new_global);
                            let _ = new_r.set_global_checkpoint_of(key, new_global);
                        }
                        new_p.refresh_index(INDEX_NAME).expect("refresh new p");
                        new_r.refresh_index(INDEX_NAME).expect("refresh new r");
                    }
                }

                // Both copies MUST agree on every single id, source, version, seq_no, and term!
                let live_a = assert_no_duplicates(&eng_a, seed, &format!("crash a step={step}"));
                let live_b = assert_no_duplicates(&eng_b, seed, &format!("crash b step={step}"));
                assert_eq!(
                    live_a, live_b,
                    "seed={seed:#x} step={step}: search mismatch between copies after crash+resync"
                );
                for id in &all_ids {
                    let da = eng_a.get_doc(INDEX_NAME, id, true, false).expect("get a");
                    let db = eng_b.get_doc(INDEX_NAME, id, true, false).expect("get b");
                    assert_eq!(
                        da.as_ref().map(|d| (
                            d.version,
                            d.seq_no,
                            d.primary_term,
                            d.source.as_ref()
                        )),
                        db.as_ref().map(|d| (
                            d.version,
                            d.seq_no,
                            d.primary_term,
                            d.source.as_ref()
                        )),
                        "seed={seed:#x} step={step}: doc mismatch id={id}"
                    );
                }
                // Rebuild model from the surviving agreed state (since unconfirmed in-flight ops
                // may legitimately be dropped or kept depending on which copy was promoted).
                model.clear();
                for id in &all_ids {
                    if let Some(d) = eng_a.get_doc(INDEX_NAME, id, true, false).expect("sync") {
                        let n = serde_json::from_slice::<serde_json::Value>(&d.source)
                            .expect("json")["n"]
                            .as_u64()
                            .expect("n");
                        model.insert(id.clone(), (n, d.version, d.seq_no as u64));
                    }
                }
            }
        }
    }

    // Final convergence check against model and between copies.
    let (eng_p, eng_r) = if primary_is_a {
        (&eng_a, &eng_b)
    } else {
        (&eng_b, &eng_a)
    };
    deliver_in_flight(&mut rng, eng_r, &mut in_flight, true);
    eng_p.refresh_index(INDEX_NAME).expect("final refresh p");
    eng_r.refresh_index(INDEX_NAME).expect("final refresh r");
    assert_matches_model(&eng_a, &model, &all_ids, seed, "final copy a");
    assert_matches_model(&eng_b, &model, &all_ids, seed, "final copy b");
    // Stop background merges before `TempDir` removes the shard directories on drop.
    crash_engine(eng_a, pers_a);
    crash_engine(eng_b, pers_b);
}

fn copy_dir_all(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).expect("create snapshot dir");
    for entry in std::fs::read_dir(src).expect("read src dir") {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        let target = dst.join(entry.file_name());
        if path.is_dir() {
            copy_dir_all(&path, &target);
        } else {
            std::fs::copy(&path, &target).expect("copy file");
        }
    }
}

fn set_durability(engine: &SingleNodeEngine, mode: &str) {
    let mut update = quorix_common::IndexSettingsUpdate::default();
    update.extra.insert(
        "index.translog.durability".to_owned(),
        Some(mode.to_owned()),
    );
    engine
        .update_settings(INDEX_NAME, update)
        .expect("update durability setting");
}

fn toggle_refresh_and_replicas(engine: &SingleNodeEngine, enable_refresh_and_replica: bool) {
    let update = quorix_common::IndexSettingsUpdate {
        number_of_replicas: Some(u32::from(enable_refresh_and_replica)),
        refresh_interval_ms: Some(if enable_refresh_and_replica {
            1_000
        } else {
            u64::MAX
        }),
        ..Default::default()
    };
    let _ = engine.update_settings(INDEX_NAME, update);
}

fn scan_wal_chain_and_retire(persistence: &DiskNodePersistence, key: ShardKey) -> (bool, bool) {
    let wal_dir = persistence.shard_dir_for(INDEX_NAME, key).join("wal");
    let Ok(rd) = std::fs::read_dir(&wal_dir) else {
        return (false, false);
    };
    let mut saw_chain = false;
    let mut min_gen = u64::MAX;
    let mut saw_recycled = false;
    for entry in rd.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if quorix_storage::parse_wal_recycle_filename(&name).is_some() {
            saw_recycled = true;
            continue;
        }
        if let Some(g) = quorix_storage::parse_wal_segment_filename(&name) {
            min_gen = min_gen.min(g);
            if let Ok(mut f) = std::fs::File::open(entry.path()) {
                use std::io::Read;
                let mut hdr = [0u8; 40];
                if f.read_exact(&mut hdr).is_ok()
                    && let Ok(h) = quorix_storage::WalFrameHeader::from_bytes(&hdr)
                    && (h.flags & (quorix_storage::FLAG_CONT_MID | quorix_storage::FLAG_CONT_END))
                        != 0
                {
                    saw_chain = true;
                }
            }
        }
    }
    let saw_retire = saw_recycled || (min_gen != u64::MAX && min_gen > 1);
    (saw_chain, saw_retire)
}

/// Invariants verified by `three_copy_history_floor_crash_model`:
/// 1. A write answered with `durability: request` is never lost (unless `allocate_stale_primary`
///    with `accept_data_loss: true` was given, or every present copy that held it was wiped or
///    rolled back).
/// 2. A sequence number answered with `durability: request` never gets a different content.
///    (A write answered only with `durability: async` may be lost on crash and its sequence number
///    may later be reused.)
/// 3. At rest after promotion, no two in-sync copies hold different content under any sequence
///    number or disagree on live documents.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn three_copy_history_floor_crash_model() {
    let seed = parse_seed();
    let steps = parse_steps(80);
    let mut rng = Lcg(seed);

    let disks = [
        NodeDisk::with_wal_segment_bytes(
            "three-a",
            IndexUuid::from_bytes([0x91; 16]),
            "node-a",
            16 * 1024,
        ),
        NodeDisk::with_wal_segment_bytes(
            "three-b",
            IndexUuid::from_bytes([0x92; 16]),
            "node-b",
            16 * 1024,
        ),
        NodeDisk::with_wal_segment_bytes(
            "three-c",
            IndexUuid::from_bytes([0x93; 16]),
            "node-c",
            16 * 1024,
        ),
    ];
    let mut term = 1u64;
    let hooks = [
        Arc::new(CaptureHook::new(term)),
        Arc::new(CaptureHook::new(term)),
        Arc::new(CaptureHook::new(term)),
    ];

    let mut pers: [Option<Arc<DiskNodePersistence>>; 3] = [None, None, None];
    let mut engs: [Option<Arc<SingleNodeEngine>>; 3] = [None, None, None];
    let mut stores_drop = Vec::new();

    let p0 = disks[0].open_persistence();
    let (s0, e0) = disks[0].open_engine(&p0);
    e0.set_replication_hook(Arc::clone(&hooks[0]) as Arc<dyn ReplicationHook>)
        .expect("hook 0");
    let meta = e0
        .create_index(INDEX_NAME, MAPPING)
        .expect("create index 0");
    let uuid = meta.uuid;
    let key = ShardKey::whole(uuid);
    stores_drop.push(s0);
    pers[0] = Some(p0);
    engs[0] = Some(e0);

    for i in 1..3 {
        let p = disks[i].open_persistence();
        let (s, e) = disks[i].open_engine(&p);
        e.set_replication_hook(Arc::clone(&hooks[i]) as Arc<dyn ReplicationHook>)
            .expect("hook");
        s.apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid,
            name: meta.name.clone(),
            settings: meta.settings.clone(),
            mapping: meta.mapping.clone(),
            shards: meta.shards.to_vec(),
            primary_terms: Vec::new(),
        })
        .expect("create index replica");
        e.apply_cluster_state().expect("apply state replica");
        stores_drop.push(s);
        pers[i] = Some(p);
        engs[i] = Some(e);
    }
    drop(stores_drop);

    let mut present = [true; 3];
    let mut in_sync = [true; 3];
    let mut primary_idx: usize = 0;
    let mut primary_active = true;
    let mut history_floor: i64 = -1;
    let mut history_floor_holder: Option<usize> = None;
    let mut async_mode = false;
    let mut next_val = 1u64;
    let mut accept_data_loss_used = false;
    let mut snapshots: [Option<PathBuf>; 3] = [None, None, None];
    let snap_root = TempDir::new("three-snaps");

    // Track confirmed `durability: request` operations and every copy holding each seq_no.
    let mut confirmed_request: BTreeMap<u64, (String, u64)> = BTreeMap::new();
    let mut confirmed_content: BTreeMap<u64, (String, u64)> = BTreeMap::new();
    let mut holders: BTreeMap<u64, [bool; 3]> = BTreeMap::new();
    let mut all_ids: BTreeSet<String> = BTreeSet::new();
    let mut in_flight: Vec<ReplicatedOp> = Vec::new();
    let mut data_loss_ids: BTreeSet<String> = BTreeSet::new();

    let check_confirmed_content = |confirmed: &mut BTreeMap<u64, (String, u64)>,
                                   seq: u64,
                                   id: &str,
                                   n: u64,
                                   seed: u64,
                                   step: u64| {
        if let Some(prev) = confirmed.get(&seq) {
            assert_eq!(
                prev,
                &(id.to_owned(), n),
                "seed={seed:#x} step={step}: confirmed request seq_no {seq} has two contents: prev={prev:?} new=({id}, {n})"
            );
        } else {
            confirmed.insert(seq, (id.to_owned(), n));
        }
    };

    let open_fresh = |idx: usize,
                      disks: &[NodeDisk; 3],
                      hooks: &[Arc<CaptureHook>; 3],
                      meta: &quorix_common::IndexMetadata|
     -> (Arc<DiskNodePersistence>, Arc<SingleNodeEngine>) {
        let _ = std::fs::remove_dir_all(disks[idx].data_dir());
        let p = disks[idx].open_persistence();
        let (s, e) = disks[idx].open_engine(&p);
        e.set_replication_hook(Arc::clone(&hooks[idx]) as Arc<dyn ReplicationHook>)
            .expect("hook fresh");
        s.apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid: meta.uuid,
            name: meta.name.clone(),
            settings: meta.settings.clone(),
            mapping: meta.mapping.clone(),
            shards: meta.shards.to_vec(),
            primary_terms: Vec::new(),
        })
        .expect("recreate index fresh");
        e.apply_cluster_state().expect("apply state fresh");
        drop(s);
        (p, e)
    };

    let mut snap_seq = 0u64;
    let mut saw_cross_file_chain = false;
    let mut saw_wal_retire = false;
    for step in 0..steps {
        match rng.next(14) {
            0..=3 if primary_active && present[primary_idx] && in_sync[primary_idx] => {
                // Write on active primary under current durability mode; occasionally write a
                // 20 KiB payload so 16 KiB WAL segments exercise cross-file continuation chains.
                let id = format!("k{}", rng.next(12));
                all_ids.insert(id.clone());
                let eng_p = engs[primary_idx].as_ref().expect("primary");
                let val = next_val;
                next_val += 1;
                let body = if rng.next(6) == 0 {
                    format!(r#"{{"n":{val},"pad":"{}"}}"#, "p".repeat(20_000))
                } else {
                    format!(r#"{{"n":{val}}}"#)
                };
                let out = eng_p
                    .index_doc(
                        INDEX_NAME,
                        Some(&id),
                        body.as_bytes(),
                        &WriteOptions::default(),
                    )
                    .expect("index doc");
                if let Some(p_p) = &pers[primary_idx] {
                    let (c, r) = scan_wal_chain_and_retire(p_p, key);
                    saw_cross_file_chain |= c;
                    saw_wal_retire |= r;
                }
                let seq = out.seq_no as u64;
                let captured = hooks[primary_idx].drain();
                for op in &captured {
                    holders.entry(op.seq_no).or_insert([false; 3])[primary_idx] = true;
                }
                if !async_mode {
                    // `durability: request`: deliver to every present `in_sync` copy before confirming.
                    let mut all_ack = true;
                    for r in 0..3 {
                        if r != primary_idx && present[r] && in_sync[r] {
                            let res = engs[r]
                                .as_ref()
                                .expect("replica")
                                .apply_replicated_ops_with_mode(
                                    key,
                                    term,
                                    captured.clone(),
                                    rng.next(2) == 0,
                                    false,
                                );
                            if res.is_ok() {
                                for op in &captured {
                                    holders.entry(op.seq_no).or_insert([false; 3])[r] = true;
                                }
                            } else {
                                in_sync[r] = false;
                                all_ack = false;
                            }
                        }
                    }
                    if all_ack {
                        check_confirmed_content(&mut confirmed_content, seq, &id, val, seed, step);
                        confirmed_request.insert(seq, (id, val));
                    }
                } else {
                    in_flight.extend(captured);
                    if rng.next(2) == 0 && !in_flight.is_empty() {
                        let batch = std::mem::take(&mut in_flight);
                        for r in 0..3 {
                            if r != primary_idx && present[r] && in_sync[r] && rng.next(2) == 0 {
                                let bt = batch.iter().map(|o| o.primary_term).max().unwrap_or(term);
                                if engs[r]
                                    .as_ref()
                                    .expect("replica")
                                    .apply_replicated_ops_with_mode(
                                        key,
                                        bt,
                                        batch.clone(),
                                        false,
                                        false,
                                    )
                                    .is_ok()
                                {
                                    for op in &batch {
                                        holders.entry(op.seq_no).or_insert([false; 3])[r] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            4 => {
                // Toggle `durability: async` <-> `request` and `refresh_interval`/`replicas` settings.
                async_mode = !async_mode;
                let mode = if async_mode { "async" } else { "request" };
                for e in engs.iter().flatten() {
                    set_durability(e, mode);
                    toggle_refresh_and_replicas(e, !async_mode);
                }
            }
            5 => {
                // Flush/refresh/merge on a random present copy.
                let idx = rng.next(3) as usize;
                if let Some(e) = &engs[idx] {
                    match rng.next(3) {
                        0 => {
                            let _ = e.refresh_index(INDEX_NAME);
                        }
                        1 => {
                            let _ = e.flush_index(INDEX_NAME);
                        }
                        _ => {
                            let _ = e.forcemerge_indices(
                                &[INDEX_NAME.to_owned()],
                                Some(1),
                                false,
                                false,
                            );
                        }
                    }
                }
            }
            6 => {
                // Advance global checkpoint on present in-sync copies.
                let locals: Vec<i64> = (0..3)
                    .filter(|&i| present[i] && in_sync[i])
                    .filter_map(|i| engs[i].as_ref()?.checkpoints_of(key).ok().map(|c| c.local))
                    .collect();
                if let Some(&g) = locals.iter().min()
                    && g >= 0
                {
                    for i in 0..3 {
                        if present[i]
                            && in_sync[i]
                            && let Some(e) = &engs[i]
                        {
                            let _ = e.set_global_checkpoint_of(key, g);
                        }
                    }
                }
            }
            7 => {
                // Save an older disk image snapshot for rollback testing.
                let idx = rng.next(3) as usize;
                if present[idx]
                    && let (Some(e), Some(p)) = (engs[idx].take(), pers[idx].take())
                {
                    let _ = e.flush_index(INDEX_NAME);
                    crash_engine(e, p);
                    snap_seq += 1;
                    let dst = snap_root.path().join(format!("snap-{idx}-{snap_seq}"));
                    copy_dir_all(&disks[idx].data_dir(), &dst);
                    snapshots[idx] = Some(dst);
                    let (np, ne) = disks[idx].reopen_with_recovery(
                        key,
                        false,
                        Some(Arc::clone(&hooks[idx]) as Arc<dyn ReplicationHook>),
                    );
                    if async_mode {
                        set_durability(&ne, "async");
                    }
                    pers[idx] = Some(np);
                    engs[idx] = Some(ne);
                    // Restoring an older disk image removes this copy from `in_sync` whenever
                    // another intact copy remains (matching `NodeLeft` / wipe), so it cannot
                    // masquerade as an intact in-sync copy while holding stale data below `global`.
                    if in_sync[idx] && in_sync.iter().filter(|&&s| s).count() > 1 {
                        in_sync[idx] = false;
                    }
                }
            }
            8 => {
                // "Disk of a copy is empty": wipe one copy (never all three).
                let idx = rng.next(3) as usize;
                if (0..3).filter(|&i| present[i]).count() >= 2 && idx != primary_idx {
                    if let (Some(e), Some(p)) = (engs[idx].take(), pers[idx].take()) {
                        crash_engine(e, p);
                    }
                    for h in holders.values_mut() {
                        h[idx] = false;
                    }
                    let (np, ne) = open_fresh(idx, &disks, &hooks, &meta);
                    if async_mode {
                        set_durability(&ne, "async");
                    }
                    pers[idx] = Some(np);
                    engs[idx] = Some(ne);
                    in_sync[idx] = false;
                }
            }
            9 => {
                // "Disk of a copy goes back to an older image": restore saved snapshot.
                let idx = rng.next(3) as usize;
                if let Some(snap) = snapshots[idx].clone()
                    && idx != primary_idx
                {
                    if let (Some(e), Some(p)) = (engs[idx].take(), pers[idx].take()) {
                        crash_engine(e, p);
                    }
                    let _ = std::fs::remove_dir_all(disks[idx].data_dir());
                    copy_dir_all(&snap, &disks[idx].data_dir());
                    let (np, ne) = disks[idx].reopen_with_recovery(
                        key,
                        false,
                        Some(Arc::clone(&hooks[idx]) as Arc<dyn ReplicationHook>),
                    );
                    if async_mode {
                        set_durability(&ne, "async");
                    }
                    let max_after = ne.checkpoints_of(key).map(|c| c.local).unwrap_or(-1);
                    for (&s, h) in holders.iter_mut() {
                        if s as i64 > max_after {
                            h[idx] = false;
                        }
                    }
                    pers[idx] = Some(np);
                    engs[idx] = Some(ne);
                    // Restoring an older disk image removes this copy from `in_sync` whenever
                    // another intact copy remains (matching `NodeLeft` / wipe), so it cannot
                    // masquerade as an intact in-sync copy while holding stale data below `global`.
                    if in_sync[idx] && in_sync.iter().filter(|&&s| s).count() > 1 {
                        in_sync[idx] = false;
                    }
                }
            }
            10 if !primary_active => {
                // Explicit `allocate_stale_primary` with `accept_data_loss: true`.
                if let Some(target) = (0..3).find(|&i| present[i] && in_sync[i]) {
                    let target_local = engs[target]
                        .as_ref()
                        .expect("target")
                        .checkpoints_of(key)
                        .map(|c| c.local)
                        .unwrap_or(-1);
                    accept_data_loss_used = true;
                    // Confirmed ops strictly above target_local may now be lost.
                    let lost: Vec<u64> = confirmed_request
                        .keys()
                        .copied()
                        .filter(|&s| s as i64 > target_local)
                        .collect();
                    for s in lost {
                        confirmed_content.remove(&s);
                        if let Some((id, _)) = confirmed_request.remove(&s) {
                            data_loss_ids.insert(id);
                        }
                    }
                    history_floor = -1;
                    history_floor_holder = None;
                    primary_idx = target;
                    in_sync = [false; 3];
                    in_sync[target] = true;
                    primary_active = true;
                    term += 1;
                    for h in &hooks {
                        h.set_term(term);
                    }
                    let _ = engs[target]
                        .as_ref()
                        .expect("target")
                        .set_primary_term_of(key, term);
                }
            }
            _ => {
                // Full crash & promotion round (including async tail loss, mid-promotion node
                // leave, and crash-after-hearing-before-RaiseHistoryFloor-commit).
                let crash_before_commit = rng.next(5) == 0;
                let leave_mid_promo = rng.next(5) == 0;
                let async_tail_loss = async_mode && rng.next(2) == 0 && !in_flight.is_empty();

                let mut saved_wal: Option<(PathBuf, BTreeMap<PathBuf, u64>)> = None;
                if async_tail_loss && let Some(p_pers) = &pers[primary_idx] {
                    let wal_dir = p_pers.shard_dir_for(INDEX_NAME, key).join("wal");
                    let mut snap = BTreeMap::new();
                    if let Ok(entries) = std::fs::read_dir(&wal_dir) {
                        for entry in entries.flatten() {
                            let path = entry.path();
                            if path.extension().and_then(|e| e.to_str()) == Some("qwal")
                                && let Ok(m) = std::fs::metadata(&path)
                            {
                                snap.insert(path, m.len());
                            }
                        }
                    }
                    let batch = std::mem::take(&mut in_flight);
                    for op in &batch {
                        if let Some(h) = holders.get_mut(&op.seq_no) {
                            h[primary_idx] = false;
                        }
                    }
                    for r in 0..3 {
                        if r != primary_idx && present[r] && in_sync[r] {
                            let er = engs[r].as_ref().expect("r");
                            let bt = batch.iter().map(|o| o.primary_term).max().unwrap_or(term);
                            if er
                                .apply_replicated_ops_with_mode(
                                    key,
                                    bt,
                                    batch.clone(),
                                    false,
                                    false,
                                )
                                .is_ok()
                            {
                                for op in &batch {
                                    holders.entry(op.seq_no).or_insert([false; 3])[r] = true;
                                }
                                if let Ok(cp) = er.checkpoints_of(key)
                                    && cp.local >= 0
                                {
                                    let _ = er.set_global_checkpoint_of(key, cp.local);
                                }
                            }
                        }
                    }
                    saved_wal = Some((wal_dir, snap));
                }
                in_flight.clear();

                for i in 0..3 {
                    if let (Some(e), Some(p)) = (engs[i].take(), pers[i].take()) {
                        e.stop_merges();
                        drop(e);
                        let deadline =
                            std::time::Instant::now() + std::time::Duration::from_secs(10);
                        while Arc::strong_count(&p) > 1 {
                            assert!(
                                std::time::Instant::now() < deadline,
                                "seed={seed:#x}: merge thread held persistence"
                            );
                            std::thread::yield_now();
                        }
                        if i == primary_idx
                            && let Some((ref wal_dir, ref snap)) = saved_wal
                            && let Ok(entries) = std::fs::read_dir(wal_dir)
                        {
                            for entry in entries.flatten() {
                                let path = entry.path();
                                if path.extension().and_then(|e| e.to_str()) != Some("qwal") {
                                    continue;
                                }
                                if let Some(&len) = snap.get(&path) {
                                    if let Ok(f) =
                                        std::fs::OpenOptions::new().write(true).open(&path)
                                    {
                                        let _ = f.set_len(len);
                                    }
                                } else {
                                    let _ = std::fs::remove_file(&path);
                                }
                            }
                        }
                        drop(p);
                    }
                }

                // Reopen all present nodes (unless a random node stayed down this round).
                let left_node = if leave_mid_promo {
                    Some(rng.next(3) as usize)
                } else {
                    None
                };
                // Match `cluster.rs` `NodeLeft`: a node that leaves drops out of `in_sync`
                // whenever another copy remains in sync, so a returning node never rejoins
                // `in_sync` blindly with stale or divergent data.
                if let Some(gone) = left_node
                    && in_sync[gone]
                    && in_sync.iter().filter(|&&s| s).count() > 1
                {
                    in_sync[gone] = false;
                }
                for i in 0..3 {
                    present[i] = left_node != Some(i);
                    if present[i] {
                        let (np, ne) = disks[i].reopen_with_recovery(
                            key,
                            false,
                            Some(Arc::clone(&hooks[i]) as Arc<dyn ReplicationHook>),
                        );
                        if async_mode {
                            set_durability(&ne, "async");
                        }
                        pers[i] = Some(np);
                        engs[i] = Some(ne);
                    }
                }
                // Pick a candidate among present `in_sync` copies only; if none is present the
                // shard stays red until one returns (never promote a wiped non-`in_sync` copy).
                let Some(cand) = (0..3).find(|&i| present[i] && in_sync[i]) else {
                    primary_active = false;
                    continue;
                };
                primary_idx = cand;
                term += 1;
                for h in &hooks {
                    h.set_term(term);
                }

                // Step 1: own durable global > local raises floor.
                let ec = engs[cand].as_ref().expect("cand");
                let _ = ec.set_primary_term_of(key, term);
                let own_cp = ec.checkpoints_of(key).expect("own cp");
                if own_cp.global > own_cp.local && own_cp.global > history_floor {
                    history_floor = own_cp.global;
                    history_floor_holder = Some(cand);
                }

                // Step 2: ask all present in_sync + history_floor_holder.
                let mut replies: Vec<(usize, quorix_http::Checkpoints)> = Vec::new();
                for i in 0..3 {
                    if i == cand || !present[i] {
                        continue;
                    }
                    let ask = in_sync[i] || history_floor_holder == Some(i);
                    if !ask {
                        continue;
                    }
                    let ei = engs[i].as_ref().expect("peer");
                    let _ = ei.set_primary_term_of(key, term);
                    if let Ok(cp) = ei.checkpoints_of(key) {
                        replies.push((i, cp));
                    }
                }

                // Step 3: commit RaiseHistoryFloor (or simulate crash before commit).
                if !crash_before_commit
                    && let Some((holder, rcp)) = replies
                        .iter()
                        .filter(|(_, cp)| cp.global > own_cp.local && cp.global > history_floor)
                        .max_by_key(|(_, cp)| cp.global)
                {
                    history_floor = rcp.global;
                    history_floor_holder = Some(*holder);
                }

                // Step 4: pull from own.local, following `promotion.rs` on errors: a local apply
                // failure aborts promotion; a copy error on an ahead peer (`global > own.local`)
                // keeps that peer in `in_sync` and aborts promotion; a copy error on a non-ahead
                // `in_sync` peer fails that peer out of `in_sync`.
                let mut highest_max = own_cp.max_seq_no;
                let mut pull_aborted = false;
                for &(peer, ref pcp) in &replies {
                    if in_sync[peer] && pcp.max_seq_no > highest_max {
                        highest_max = pcp.max_seq_no;
                    }
                    match engs[peer]
                        .as_ref()
                        .expect("peer")
                        .ops_above_of(key, own_cp.local)
                    {
                        Ok(pulled) if !pulled.is_empty() => {
                            if engs[cand]
                                .as_ref()
                                .expect("cand")
                                .apply_replicated_ops_with_mode(key, term, pulled, true, true)
                                .is_err()
                            {
                                pull_aborted = true;
                                break;
                            }
                        }
                        Ok(_) => {}
                        Err(_) => {
                            if pcp.global > own_cp.local {
                                pull_aborted = true;
                                break;
                            }
                            if in_sync[peer] {
                                in_sync[peer] = false;
                            }
                        }
                    }
                }
                if pull_aborted {
                    primary_active = false;
                    continue;
                }
                if engs[cand]
                    .as_ref()
                    .expect("cand")
                    .fill_gaps_through_of(key, term, highest_max)
                    .is_err()
                {
                    primary_active = false;
                    continue;
                }

                // Step 5: single activation invariant: local >= history_floor.
                let mine = engs[cand]
                    .as_ref()
                    .expect("cand")
                    .checkpoints_of(key)
                    .expect("mine");
                if history_floor >= 0 && mine.local < history_floor {
                    primary_active = false;
                } else {
                    primary_active = true;
                    // Resend to present in-sync peers; any failure removes the peer from `in_sync`
                    // just as `promotion.rs` commits `CopyFailed` for lagging copies.
                    for &(peer, _) in &replies {
                        if !in_sync[peer] {
                            continue;
                        }
                        let p_local = engs[peer]
                            .as_ref()
                            .expect("peer")
                            .checkpoints_of(key)
                            .map(|c| c.local)
                            .unwrap_or(-1);
                        match engs[cand]
                            .as_ref()
                            .expect("cand")
                            .ops_above_of(key, p_local)
                        {
                            Ok(resend) if !resend.is_empty() => {
                                if engs[peer]
                                    .as_ref()
                                    .expect("peer")
                                    .apply_replicated_ops_with_mode(key, term, resend, true, true)
                                    .is_err()
                                {
                                    in_sync[peer] = false;
                                }
                            }
                            Ok(_) => {}
                            Err(_) => {
                                in_sync[peer] = false;
                            }
                        }
                    }
                    // Verify invariants across all active copies at rest.
                    let cand_eng = engs[cand].as_ref().expect("cand");
                    let _ = cand_eng.refresh_index(INDEX_NAME);
                    let cand_live =
                        assert_no_duplicates(cand_eng, seed, &format!("3c cand step={step}"));
                    for i in 0..3 {
                        if i != cand && present[i] && in_sync[i] {
                            let peer_eng = engs[i].as_ref().expect("peer");
                            let _ = peer_eng.refresh_index(INDEX_NAME);
                            let peer_live = assert_no_duplicates(
                                peer_eng,
                                seed,
                                &format!("3c peer {i} step={step}"),
                            );
                            assert_eq!(
                                cand_live, peer_live,
                                "seed={seed:#x} step={step}: active copy mismatch between {cand} and {i}"
                            );
                            for id in &all_ids {
                                let dc = cand_eng
                                    .get_doc(INDEX_NAME, id, true, false)
                                    .expect("get cand");
                                let dp = peer_eng
                                    .get_doc(INDEX_NAME, id, true, false)
                                    .expect("get peer");
                                // Compare content, version, and seq_no (`storage_backend.rs:166`
                                // stores `max(op.primary_term, effective_term)` when resending an
                                // operation in a higher term, so `primary_term` may legitimately
                                // be higher on the resent copy).
                                assert_eq!(
                                    dc.as_ref()
                                        .map(|d| (d.version, d.seq_no, d.source.as_ref())),
                                    dp.as_ref()
                                        .map(|d| (d.version, d.seq_no, d.source.as_ref())),
                                    "seed={seed:#x} step={step}: doc mismatch id={id} between {cand} and {i}"
                                );
                            }
                        }
                    }
                    // Every confirmed `durability: request` write that still lives on at least one
                    // present copy (and was not discarded via `accept_data_loss`) must exist on primary.
                    if !accept_data_loss_used {
                        for (&seq, (id, _)) in &confirmed_request {
                            let any_present_holder = holders
                                .get(&seq)
                                .is_some_and(|h| (0..3).any(|i| present[i] && h[i]));
                            if any_present_holder && !data_loss_ids.contains(id) {
                                let doc =
                                    cand_eng.get_doc(INDEX_NAME, id, true, false).expect("get");
                                assert!(
                                    doc.is_some(),
                                    "seed={seed:#x} step={step}: confirmed request write seq={seq} id={id} lost!"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    if std::env::var_os("CRASH_COUNTS").is_some() {
        eprintln!(
            "THREE_COPY_COUNTS seed={seed:#x} chain={saw_cross_file_chain} retire={saw_wal_retire}"
        );
    }
    // Stop background merges before `TempDir` removes the shard directories on drop.
    for i in 0..3 {
        if let (Some(e), Some(p)) = (engs[i].take(), pers[i].take()) {
            crash_engine(e, p);
        }
    }
}
