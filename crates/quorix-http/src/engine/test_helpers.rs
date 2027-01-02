use super::*;

use quorix_query::parse_query_dsl;

pub(super) fn engine() -> Arc<SingleNodeEngine> {
    SingleNodeEngine::new().expect("engine")
}

pub(super) fn match_all() -> SearchRequest {
    SearchRequest::new("t", parse_query_dsl(r#"{"match_all":{}}"#).expect("query"))
}

pub(super) struct FailingWalPersistence {
    pub(super) fail: std::sync::atomic::AtomicBool,
}

impl NodePersistence for FailingWalPersistence {
    fn on_index_created(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_index_deleted(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_wal_record(
        &self,
        index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        if self.fail.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(QuorixError::Io {
                reason: format!("simulated WAL failure for [{index}]"),
                caused_by: None,
            });
        }
        Ok(())
    }

    fn on_segment_flushed(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _ulid: SegmentUlid,
        _doc_count: u32,
        _qseg_bytes: &[u8],
        _file_xxh3_128: u128,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }
}

pub(super) fn small_buffer_engine() -> Arc<SingleNodeEngine> {
    let store = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "small-buffer-test",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
    SingleNodeEngine::with_store_and_persistence(store, pools, 1024 * 1024, None).expect("engine")
}

pub(super) fn count_hits(engine: &SingleNodeEngine, index: &str, query: &str) -> u64 {
    let targets = vec![index.to_owned()];
    let request = SearchRequest::new(index, parse_query_dsl(query).expect("query"));
    engine
        .search(&targets, &request)
        .expect("search")
        .response
        .total_hits
        .value
}

/// Like [`count_hits`] with exact total tracking, so counts above the default `10000`
/// cap are not clamped.
pub(super) fn count_hits_exact(engine: &SingleNodeEngine, index: &str, query: &str) -> u64 {
    let targets = vec![index.to_owned()];
    let mut request = SearchRequest::new(index, parse_query_dsl(query).expect("query"));
    request.track_total_hits = quorix_query::TrackTotalHits::Accurate;
    engine
        .search(&targets, &request)
        .expect("search")
        .response
        .total_hits
        .value
}

pub(super) struct CoverageRecorder {
    pub(super) covered: Mutex<Vec<u64>>,
    /// Whether the recorder claims to persist live docs.
    persists: bool,
    /// `(segment, del_gen)` of every live-docs file handed over.
    pub(super) persisted: Mutex<Vec<(SegmentUlid, u64)>>,
    /// Coverage claimed by commits that carry no segment bytes.
    pub(super) replaced: Mutex<Vec<u64>>,
    /// Makes [`NodePersistence::on_segment_flushed`] fail while set.
    pub(super) fail_flushed: std::sync::atomic::AtomicBool,
}

impl CoverageRecorder {
    pub(super) fn new(persists: bool) -> Arc<Self> {
        Arc::new(Self {
            covered: Mutex::new(Vec::new()),
            persists,
            persisted: Mutex::new(Vec::new()),
            replaced: Mutex::new(Vec::new()),
            fail_flushed: std::sync::atomic::AtomicBool::new(false),
        })
    }
}

impl NodePersistence for CoverageRecorder {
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
        _op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        Ok(())
    }

    fn on_segment_flushed(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _ulid: SegmentUlid,
        _doc_count: u32,
        _qseg_bytes: &[u8],
        _file_xxh3_128: u128,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        if self.fail_flushed.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(internal("injected commit failure"));
        }
        self.covered
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(max_seq_no);
        Ok(())
    }

    fn on_segments_replaced(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        self.replaced
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(max_seq_no);
        Ok(())
    }

    fn persists_live_docs(&self) -> bool {
        self.persists
    }

    fn persist_live_docs(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        live_docs: &[Arc<LiveDocs>],
    ) -> QuorixResult<()> {
        self.persisted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend(live_docs.iter().map(|l| (l.segment_ulid(), l.del_gen())));
        Ok(())
    }
}

pub(super) fn coverage_engine(recorder: &Arc<CoverageRecorder>) -> Arc<SingleNodeEngine> {
    let store = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "coverage-test",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
    SingleNodeEngine::with_store_and_persistence(
        store,
        pools,
        8 * 1024 * 1024,
        Some(Arc::clone(recorder) as Arc<dyn NodePersistence>),
    )
    .expect("engine")
}

#[derive(Default)]
pub(super) struct FaultyStoreState {
    pub(super) segments: BTreeMap<SegmentUlid, Arc<[u8]>>,
    pub(super) del_files: BTreeMap<SegmentUlid, LiveDocs>,
    pub(super) committed_segments: Vec<SegmentUlid>,
    covered: Vec<u64>,
    pub(super) replaced: Vec<u64>,
    pub(super) fail_write_shards: HashSet<u32>,
    pub(super) fail_write_all: bool,
    /// Segment writes that still succeed before every later one fails.
    pub(super) writes_until_failure: Option<usize>,
    pub(super) fail_persist_live_docs: bool,
    pub(super) fail_on_flushed: bool,
    pub(super) fail_on_replaced: bool,
    pub(super) visible_not_durable_on_replaced: bool,
    pub(super) fail_open_mmap: bool,
    pub(super) maintenance_err_on_flushed: bool,
    pub(super) on_write: Option<Arc<dyn Fn(SegmentUlid) + Send + Sync>>,
    /// Runs once, while the next manifest-only commit is being written.
    pub(super) on_replace: Option<Box<dyn FnOnce() + Send>>,
}

pub(super) struct FaultyFileStore {
    key: ShardKey,
    state: Arc<Mutex<FaultyStoreState>>,
}

impl SegmentFileStore for FaultyFileStore {
    fn write_segment(
        &self,
        writer: QsegWriter,
    ) -> QuorixResult<(QsegWriteSummary, Arc<QsegReader>)> {
        let ulid = writer.segment_ulid();
        let hook = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let disk_full = match st.writes_until_failure.as_mut() {
                Some(0) => true,
                Some(left) => {
                    *left -= 1;
                    false
                }
                None => false,
            };
            if disk_full || st.fail_write_all || st.fail_write_shards.contains(&self.key.shard) {
                return Err(QuorixError::Io {
                    reason: "injected write_segment failure".to_owned(),
                    caused_by: None,
                });
            }
            st.on_write.clone()
        };
        if let Some(f) = hook {
            f(ulid);
        }
        let (bytes, summary) = writer.into_bytes()?;
        let shared: Arc<[u8]> = Arc::from(bytes);
        let reader = Arc::new(QsegReader::open_bytes(Arc::clone(&shared))?);
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .segments
            .insert(summary.segment_ulid, shared);
        Ok((summary, reader))
    }

    fn discard_segment(&self, ulid: SegmentUlid) {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .segments
            .remove(&ulid);
    }
}

pub(super) struct FaultyPersistence {
    use_file_store: bool,
    state: Arc<Mutex<FaultyStoreState>>,
}

impl FaultyPersistence {
    pub(super) fn new(use_file_store: bool) -> Arc<Self> {
        Arc::new(Self {
            use_file_store,
            state: Arc::new(Mutex::new(FaultyStoreState::default())),
        })
    }

    pub(super) fn state(&self) -> MutexGuard<'_, FaultyStoreState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Bytes of all segment files that were written and not discarded.
    pub(super) fn bytes_on_disk(&self) -> u64 {
        self.state().segments.values().map(|b| b.len() as u64).sum()
    }
}

impl NodePersistence for FaultyPersistence {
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
        _op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        Ok(())
    }

    fn segment_file_store(
        &self,
        _index: &str,
        key: ShardKey,
        _expected_epoch: u64,
    ) -> QuorixResult<Option<Arc<dyn SegmentFileStore>>> {
        if self.use_file_store {
            Ok(Some(Arc::new(FaultyFileStore {
                key,
                state: Arc::clone(&self.state),
            })))
        } else {
            Ok(None)
        }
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
        _primary_term: u64,
    ) -> QuorixResult<()> {
        let mut st = self.state();
        if st.fail_on_flushed {
            return Err(QuorixError::Io {
                reason: "injected on_segment_flushed failure".to_owned(),
                caused_by: None,
            });
        }
        st.segments.insert(ulid, Arc::from(qseg_bytes));
        st.committed_segments = active_segments.iter().map(|s| s.0).collect();
        st.covered.push(max_seq_no);
        Ok(())
    }

    fn on_segments_flushed_with_outcome(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        segs: &[(SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        let mut st = self.state();
        if st.fail_on_flushed {
            return Err(QuorixError::Io {
                reason: "injected on_segments_flushed failure".to_owned(),
                caused_by: None,
            });
        }
        for &(ulid, _, bytes, _) in segs {
            st.segments.insert(ulid, Arc::from(bytes));
        }
        st.committed_segments = active_segments.iter().map(|s| s.0).collect();
        st.covered.push(max_seq_no);
        if st.maintenance_err_on_flushed {
            st.maintenance_err_on_flushed = false;
            return Ok(CommitOutcome::DurableWithMaintenanceError(
                QuorixError::Io {
                    reason: "injected post-commit cleanup failure".to_owned(),
                    caused_by: None,
                },
            ));
        }
        Ok(CommitOutcome::Committed)
    }

    fn on_segments_replaced(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        let mut st = self.state();
        if st.fail_on_replaced {
            // Mirror `DiskNodePersistence::discard_staged_del_refs`: drop unreferenced staged
            // `.del` files on a `BeforeCommit` failure.
            let committed = st.committed_segments.clone();
            st.del_files.retain(|ulid, _| committed.contains(ulid));
            return Err(QuorixError::Io {
                reason: "injected on_segments_replaced failure".to_owned(),
                caused_by: None,
            });
        }
        st.committed_segments = active_segments.iter().map(|s| s.0).collect();
        st.replaced.push(max_seq_no);
        Ok(())
    }

    fn on_segments_replaced_with_outcome(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        let hook = self.state().on_replace.take();
        if let Some(hook) = hook {
            hook();
        }
        let mut st = self.state();
        if st.fail_on_replaced {
            let committed = st.committed_segments.clone();
            st.del_files.retain(|ulid, _| committed.contains(ulid));
            return Err(QuorixError::Io {
                reason: "injected on_segments_replaced failure".to_owned(),
                caused_by: None,
            });
        }
        st.committed_segments = active_segments.iter().map(|s| s.0).collect();
        st.replaced.push(max_seq_no);
        if st.visible_not_durable_on_replaced {
            st.visible_not_durable_on_replaced = false;
            return Ok(CommitOutcome::VisibleNotDurable(QuorixError::Io {
                reason: "injected fsync_dir failure".to_owned(),
                caused_by: None,
            }));
        }
        Ok(CommitOutcome::Committed)
    }

    fn open_segment_mmap(
        &self,
        _index: &str,
        _key: ShardKey,
        ulid: SegmentUlid,
    ) -> QuorixResult<Option<Arc<QsegReader>>> {
        let st = self.state();
        if st.fail_open_mmap {
            return Err(QuorixError::Io {
                reason: "injected open_segment_mmap failure".to_owned(),
                caused_by: None,
            });
        }
        let Some(bytes) = st.segments.get(&ulid).cloned() else {
            return Ok(None);
        };
        Ok(Some(Arc::new(QsegReader::open_bytes(bytes)?)))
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
        let mut st = self.state();
        if st.fail_persist_live_docs {
            return Err(QuorixError::Io {
                reason: "injected persist_live_docs failure".to_owned(),
                caused_by: None,
            });
        }
        for live in live_docs {
            st.del_files.insert(live.segment_ulid(), (**live).clone());
        }
        Ok(())
    }
}

pub(super) fn faulty_engine(persistence: &Arc<FaultyPersistence>) -> Arc<SingleNodeEngine> {
    let store = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "faulty-test",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
    SingleNodeEngine::with_store_and_persistence(
        store,
        pools,
        8 * 1024 * 1024,
        Some(Arc::clone(persistence) as Arc<dyn NodePersistence>),
    )
    .expect("engine")
}

pub(super) type ReadUnflushedHook = Box<dyn FnMut(&str) -> bool>;

thread_local! {
    pub(super) static BEFORE_READ_UNFLUSHED: std::cell::RefCell<Option<ReadUnflushedHook>> =
        const { std::cell::RefCell::new(None) };
}

pub(super) fn run_before_read_unflushed(id: &str) {
    let mut keep = false;
    let mut hook = BEFORE_READ_UNFLUSHED.with(|cell| cell.borrow_mut().take());
    if let Some(ref mut f) = hook {
        keep = f(id);
    }
    if keep {
        BEFORE_READ_UNFLUSHED.with(|cell| *cell.borrow_mut() = hook);
    }
}

pub(super) fn bulk_write_docs(
    engine: &SingleNodeEngine,
    index: &str,
    ids: &[String],
    val_base: usize,
) {
    let target = engine
        .prepare_bulk_targets(index)
        .expect("target")
        .expect("index exists")
        .into_iter()
        .next()
        .expect("unit 0");
    let bodies: Vec<Vec<u8>> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            format!(
                r#"{{"title":"{id} {}","n":{}}}"#,
                "x".repeat(400),
                val_base + i
            )
            .into_bytes()
        })
        .collect();
    let inputs: Vec<BulkIndexInput<'_>> = bodies
        .iter()
        .zip(ids.iter())
        .map(|(body, id)| BulkIndexInput {
            source: Bytes::copy_from_slice(body),
            source_str: None,
            id: Some(Cow::Borrowed(id.as_str())),
            auto_id: None,
            generated_id: false,
            create_only: false,
            if_seq_no: None,
            if_primary_term: None,
            version: None,
            version_type: None,
            concurrency: ConcurrencyCheck::None,
        })
        .collect();
    let outcomes = engine.bulk_index_documents(&target, &inputs, None);
    assert!(
        outcomes
            .iter()
            .all(|(o, _)| !matches!(o, BulkIndexOutcome::Failed(_)))
    );
}

pub(super) fn make_raw_flushed_reader(
    shard: &IndexShard,
    seed: u8,
    docs: &[(&str, u64, usize)],
) -> (SegmentUlid, Arc<QsegSegmentReader>) {
    let ulid = SegmentUlid::from_bytes([seed; 16]);
    let mut dwpt = quorix_index::DwptBuffer::new(ulid);
    for (idx, &(id, seq, pad_len)) in docs.iter().enumerate() {
        let body = format!(r#"{{"title":"{id} {}"}}"#, "x".repeat(pad_len));
        let doc = quorix_index::dwpt::DwptDocument {
            id: quorix_index::id_index::DocumentId::user_provided(id).expect("id"),
            op_type: quorix_index::dwpt::DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::new(1),
            fields: &[],
            raw_source: body.as_bytes(),
        };
        dwpt.index_document(&doc, SeqNo::new(seq + idx as u64).expect("seq"), 1)
            .expect("index");
    }
    let state = SingleNodeEngine::lock(shard);
    let info = state.sink.flush_dwpt(&dwpt).expect("flush");
    let qseg = state.sink.reader(info.segment_ulid).expect("qseg");
    (
        info.segment_ulid,
        Arc::new(QsegSegmentReader::from_qseg(qseg, None, None).expect("reader")),
    )
}

pub(super) struct FailBulkWalPersistence {
    pub(super) fail_wal: AtomicBool,
    pub(super) flushed_segments: AtomicUsize,
}

impl NodePersistence for FailBulkWalPersistence {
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
        _op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        Ok(())
    }

    fn on_wal_records_batch(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _primary_term: u64,
        _records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        if self.fail_wal.load(Ordering::Acquire) {
            return Err(internal("injected WAL append failure"));
        }
        Ok(())
    }

    fn on_segment_flushed(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _ulid: SegmentUlid,
        _doc_count: u32,
        _qseg_bytes: &[u8],
        _file_xxh3_128: u128,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        self.flushed_segments.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn on_segments_replaced(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }
}

pub(super) struct FailSpyHook {
    pub(super) replicated: Mutex<Vec<ShardKey>>,
    pub(super) failed_primaries: Mutex<Vec<ShardKey>>,
}

impl ReplicationHook for FailSpyHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait: Option<&str>,
    ) -> QuorixResult<WritePermit> {
        Ok(WritePermit {
            term: 1,
            guard: Box::new(()),
        })
    }

    fn replicate(&self, batch: OpBatch) -> QuorixResult<ShardAck> {
        self.replicated
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(batch.key);
        Ok(ShardAck::single())
    }

    fn fail_primary_shard(&self, key: ShardKey, _index: &str, _error: &QuorixError) {
        self.failed_primaries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(key);
    }
}

pub(super) struct ReopenOnceWalPersistence {
    pub(super) fail_wal: AtomicBool,
    pub(super) reopens: AtomicUsize,
    pub(super) index_name: String,
}

impl NodePersistence for ReopenOnceWalPersistence {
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
        _op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        if self.fail_wal.swap(false, Ordering::AcqRel) {
            return Err(internal("transient WAL error"));
        }
        Ok(())
    }

    fn on_wal_records_batch(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _primary_term: u64,
        _records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        if self.fail_wal.swap(false, Ordering::AcqRel) {
            return Err(internal("transient bulk WAL error"));
        }
        Ok(())
    }

    fn on_segment_flushed(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _ulid: SegmentUlid,
        _doc_count: u32,
        _qseg_bytes: &[u8],
        _file_xxh3_128: u128,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }

    fn on_segments_replaced(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }

    fn reopen_shard_data(
        &self,
        _index: &str,
        key: ShardKey,
    ) -> Option<QuorixResult<RecoveredIndexData>> {
        self.reopens.fetch_add(1, Ordering::AcqRel);
        Some(Ok(RecoveredIndexData {
            name: self.index_name.clone(),
            uuid: key.uuid,
            shard: key.shard,
            shard_dir: std::path::PathBuf::new(),
            segment_paths: Vec::new(),
            live_docs: BTreeMap::new(),
            committed_max_seq_no: -1,
            primary_term: 1,
            global_checkpoint: None,
            wal_records: Vec::new(),
        }))
    }
}
