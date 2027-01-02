use super::*;

/// Optional zero-`quorix-storage` durability hook implemented by `quorix-cli` (or embedders)
/// to persist indices, WAL records, flushed `.qseg` bundles, and atomic commits to disk
/// without violating the acyclic crate DAG (`quorix-http` never depends on `quorix-storage`).
pub trait NodePersistence: Send + Sync {
    /// Called after a new shard is created in cluster metadata.
    fn on_index_created(&self, index: &str, key: ShardKey) -> QuorixResult<()>;

    /// Called after a shard is deleted from cluster metadata.
    fn on_index_deleted(&self, index: &str, key: ShardKey) -> QuorixResult<()>;

    /// Whether this node already has files of the shard. A shard with files is recovered from
    /// them, never created empty.
    fn has_local_data(&self, _index: &str, _key: ShardKey) -> bool {
        false
    }

    /// Called synchronously before a write/delete returns OK so the WAL append is durable.
    fn on_wal_record(&self, index: &str, key: ShardKey, op: &WalOp<'_>) -> QuorixResult<()>;

    /// Called to durably persist a batch of WAL records for a single shard in one group commit.
    ///
    /// Implementations should append all entries in a single write+fsync when possible.
    /// Defaults to calling [`Self::on_wal_record`] sequentially for each entry.
    fn on_wal_records_batch(
        &self,
        index: &str,
        key: ShardKey,
        primary_term: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        for rec in records {
            let mut op = rec.as_op();
            if op.primary_term == 0 {
                op.primary_term = primary_term;
            }
            self.on_wal_record(index, key, &op)?;
        }
        Ok(())
    }

    /// Persists WAL batches for multiple shard units and returns only after every batch has
    /// completed.
    ///
    /// Implementations should enqueue every shard's records before awaiting durability so disk
    /// syncs overlap across shards. Failures are reported per [`ShardKey`] without failing sibling
    /// shards. Defaults to calling [`Self::on_wal_records_batch`] sequentially.
    fn on_wal_records_batches(
        &self,
        batches: Vec<ShardWalBatch>,
    ) -> BTreeMap<ShardKey, QuorixError> {
        let mut errors = BTreeMap::new();
        for batch in batches {
            if let Err(err) = self.on_wal_records_batch(
                &batch.index,
                batch.key,
                batch.primary_term,
                batch.records,
            ) {
                errors.insert(batch.key, err);
            }
        }
        errors
    }

    /// Tells the persistence the primary term and global checkpoint of a replicated shard. They
    /// go into the next commit, and the WAL files that hold operations above the global
    /// checkpoint are kept. `None`: no global checkpoint was set yet.
    fn on_checkpoints(
        &self,
        _index: &str,
        _key: ShardKey,
        _primary_term: u64,
        _global_checkpoint: Option<i64>,
    ) -> QuorixResult<()> {
        Ok(())
    }

    /// Called to persist a batch of WAL records when `index.translog.durability: async` is
    /// configured. Implementations may buffer/defer the fsync; defaults to the durable sync path.
    fn on_wal_records_batch_async(
        &self,
        index: &str,
        key: ShardKey,
        primary_term: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        self.on_wal_records_batch(index, key, primary_term, records)
    }

    /// Returns the lowest sequence number currently buffered in memory (not yet persisted to the
    /// WAL or committed) for `key` under `index.translog.durability: async`, or `None` when no
    /// async records are pending.
    fn async_wal_floor(&self, _key: ShardKey) -> Option<i64> {
        None
    }

    /// Called whenever a `.qseg` segment is flushed so the bundle and `commit_<gen>.qmeta`
    /// are written durably with `fsync(dir)`.
    ///
    /// `max_seq_no` is the highest sequence number whose effect is complete in the active
    /// segments (documents flushed, deletes applied) or [`NO_SEQ_NO_COVERAGE`]. Operations above
    /// it may still be buffered, so their WAL records must stay replayable.
    #[allow(clippy::too_many_arguments)]
    fn on_segment_flushed(
        &self,
        index: &str,
        key: ShardKey,
        ulid: SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<()>;

    /// Called whenever a batch of `.qseg` segments is flushed so all bundles are persisted before
    /// a single manifest commit (`commit_<gen>.qmeta`) and durability barrier.
    ///
    /// Defaults to calling [`Self::on_segment_flushed`] sequentially for each segment.
    #[allow(clippy::too_many_arguments)]
    fn on_segments_flushed(
        &self,
        index: &str,
        key: ShardKey,
        segs: &[(SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<()> {
        for &(ulid, doc_count, qseg_bytes, file_xxh3_128) in segs {
            self.on_segment_flushed(
                index,
                key,
                ulid,
                doc_count,
                qseg_bytes,
                file_xxh3_128,
                active_segments,
                max_seq_no,
                primary_term,
            )?;
        }
        Ok(())
    }

    /// Like [`Self::on_segments_flushed`], but distinguishes pre-commit errors (`Err`),
    /// post-rename non-durable commits ([`CommitOutcome::VisibleNotDurable`]), and durable
    /// commits with failed post-commit cleanup ([`CommitOutcome::DurableWithMaintenanceError`]).
    #[allow(clippy::too_many_arguments)]
    fn on_segments_flushed_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        segs: &[(SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.on_segments_flushed(index, key, segs, active_segments, max_seq_no, primary_term)
            .map(|()| CommitOutcome::Committed)
    }

    /// Re-opens a persisted `.qseg` segment as a read-only OS `mmap`-backed [`QsegReader`]
    /// so heap byte buffers can be released immediately after durability.
    fn open_segment_mmap(
        &self,
        _index: &str,
        _key: ShardKey,
        _ulid: SegmentUlid,
    ) -> QuorixResult<Option<Arc<quorix_index::qseg::QsegReader>>> {
        Ok(None)
    }

    /// Returns the store that streams flushed and merged `.qseg` bundles straight to their
    /// durable files for `(index, key)`, or `None` when the persistence layer wants the raw
    /// bytes through [`Self::on_segment_flushed`] instead.
    ///
    /// Segments written through the store are already durable and mapped; they are committed
    /// with [`Self::on_segments_replaced`].
    fn segment_file_store(
        &self,
        _index: &str,
        _key: ShardKey,
    ) -> QuorixResult<Option<Arc<dyn SegmentFileStore>>> {
        Ok(None)
    }

    /// Rewrites `commit_<gen>.qmeta` for a new active segment set without handing over segment
    /// bytes: used when every document of the merged segments was deleted, and to commit
    /// segments that a [`SegmentFileStore`] already wrote durably. `max_seq_no` has the meaning
    /// described at [`Self::on_segment_flushed`].
    fn on_segments_replaced(
        &self,
        _index: &str,
        _key: ShardKey,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }

    /// Like [`Self::on_segments_replaced`], but distinguishes pre-commit errors (`Err`),
    /// post-rename non-durable commits ([`CommitOutcome::VisibleNotDurable`]), and durable
    /// commits with failed post-commit cleanup ([`CommitOutcome::DurableWithMaintenanceError`]).
    fn on_segments_replaced_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.on_segments_replaced(index, key, active_segments, max_seq_no, primary_term)
            .map(|()| CommitOutcome::Committed)
    }

    /// Commits the segment set a merge produced. Unlike [`Self::on_segments_replaced`] it must
    /// not advance the commit's sequence-number coverage or the WAL floor: documents and deletes
    /// acknowledged while the merge ran are in no segment file, so their WAL records have to stay
    /// replayable. The default forwards to [`Self::on_segments_replaced`] with no coverage claim.
    fn on_segments_merged(
        &self,
        index: &str,
        key: ShardKey,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_segments_replaced(
            index,
            key,
            active_segments,
            NO_SEQ_NO_COVERAGE,
            primary_term,
        )
    }

    /// Like [`Self::on_segments_merged`], returning [`CommitOutcome`].
    fn on_segments_merged_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.on_segments_merged(index, key, active_segments, primary_term)
            .map(|()| CommitOutcome::Committed)
    }

    /// Persists a merged `.qseg` segment that was built in memory and commits the segment set
    /// that contains it. Like [`Self::on_segments_merged`] it must not advance the commit's
    /// sequence-number coverage or the WAL floor. The default forwards to
    /// [`Self::on_segment_flushed`] with no coverage claim.
    #[allow(clippy::too_many_arguments)]
    fn on_merged_segment_flushed(
        &self,
        index: &str,
        key: ShardKey,
        ulid: SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_segment_flushed(
            index,
            key,
            ulid,
            doc_count,
            qseg_bytes,
            file_xxh3_128,
            active_segments,
            NO_SEQ_NO_COVERAGE,
            primary_term,
        )
    }

    /// Like [`Self::on_merged_segment_flushed`], returning [`CommitOutcome`].
    #[allow(clippy::too_many_arguments)]
    fn on_merged_segment_flushed_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        ulid: SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.on_merged_segment_flushed(
            index,
            key,
            ulid,
            doc_count,
            qseg_bytes,
            file_xxh3_128,
            active_segments,
            primary_term,
        )
        .map(|()| CommitOutcome::Committed)
    }

    /// Returns `true` when [`Self::persist_live_docs`] stores the live docs (deletes and
    /// overwrites of published documents) durably and every later commit references them. The
    /// engine then lets a commit claim the deletes that it persisted; otherwise the WAL records
    /// of those deletes stay replayable until a merge drops the deleted documents.
    fn persists_live_docs(&self) -> bool {
        false
    }

    /// Returns the monotonic epoch of the persistence handle that backs `key`, if tracked.
    fn shard_handle_epoch(&self, _key: ShardKey) -> Option<u64> {
        None
    }

    /// Epoch-checked [`Self::on_segments_flushed_with_outcome`].
    #[allow(clippy::too_many_arguments)]
    fn on_segments_flushed_for_epoch(
        &self,
        index: &str,
        key: ShardKey,
        _expected_epoch: Option<u64>,
        segs: &[(SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.on_segments_flushed_with_outcome(
            index,
            key,
            segs,
            active_segments,
            max_seq_no,
            primary_term,
        )
    }

    /// Epoch-checked [`Self::on_segments_replaced_with_outcome`].
    fn on_segments_replaced_for_epoch(
        &self,
        index: &str,
        key: ShardKey,
        _expected_epoch: Option<u64>,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.on_segments_replaced_with_outcome(
            index,
            key,
            active_segments,
            max_seq_no,
            primary_term,
        )
    }

    /// Epoch-checked [`Self::on_segments_merged_with_outcome`].
    fn on_segments_merged_for_epoch(
        &self,
        index: &str,
        key: ShardKey,
        _expected_epoch: Option<u64>,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.on_segments_merged_with_outcome(index, key, active_segments, primary_term)
    }

    /// Epoch-checked [`Self::on_merged_segment_flushed_with_outcome`].
    #[allow(clippy::too_many_arguments)]
    fn on_merged_segment_flushed_for_epoch(
        &self,
        index: &str,
        key: ShardKey,
        _expected_epoch: Option<u64>,
        ulid: SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.on_merged_segment_flushed_with_outcome(
            index,
            key,
            ulid,
            doc_count,
            qseg_bytes,
            file_xxh3_128,
            active_segments,
            primary_term,
        )
    }

    /// Durably writes the live docs of the segments whose deletes changed since they were last
    /// persisted (one `.del` file per segment, generation in the name), including the file and
    /// directory `fsync`. Called right before the commit that must reference them; every
    /// following commit keeps referencing the newest file of a segment until it is replaced or
    /// the segment is retired. Only called when [`Self::persists_live_docs`] is `true`.
    fn persist_live_docs(
        &self,
        _index: &str,
        _key: ShardKey,
        _live_docs: &[Arc<LiveDocs>],
    ) -> QuorixResult<()> {
        Ok(())
    }

    /// Epoch-checked [`Self::persist_live_docs`].
    fn persist_live_docs_for_epoch(
        &self,
        index: &str,
        key: ShardKey,
        _expected_epoch: Option<u64>,
        live_docs: &[Arc<LiveDocs>],
    ) -> QuorixResult<()> {
        self.persist_live_docs(index, key, live_docs)
    }

    /// Pins the files of the newest commit of a shard against merge and deletion until the
    /// returned value is dropped, so that another node can copy them.
    fn pin_commit(&self, _index: &str, _key: ShardKey) -> QuorixResult<Box<dyn CommitPin>> {
        Err(QuorixError::IllegalState {
            reason: "this persistence cannot serve the files of an index".to_owned(),
        })
    }

    /// Starts the replacement of the copy of a shard by received files: a new directory next to
    /// the live one. Dropping the store before [`Self::install_recovered`] removes it.
    fn begin_recovery(&self, _index: &str, _key: ShardKey) -> QuorixResult<Box<dyn RecoveryStore>> {
        Err(QuorixError::IllegalState {
            reason: "this persistence cannot receive the files of an index".to_owned(),
        })
    }

    /// Starts the replacement of a shard copy belonging to `history_id` (`0` for the initial
    /// lineage). Implementations skip reusing files from a different lineage and stamp
    /// `history_id` before sealing the recovered copy.
    fn begin_recovery_with_history(
        &self,
        index: &str,
        key: ShardKey,
        _history_id: u64,
    ) -> QuorixResult<Box<dyn RecoveryStore>> {
        self.begin_recovery(index, key)
    }

    /// Returns the lineage id recorded on disk for `key`: `None` if no shard directory exists,
    /// `Some(0)` if a legacy directory exists without a history marker, or `Some(id)`.
    fn local_history_id(&self, _index: &str, _key: ShardKey) -> QuorixResult<Option<u64>> {
        Ok(None)
    }

    /// Durably records `history_id` on the existing shard directory of `key`.
    fn set_local_history_id(
        &self,
        _index: &str,
        _key: ShardKey,
        _history_id: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }

    /// Reports `(has_data, history_id)` for `key` on disk without creating or modifying files
    /// (other than completing an interrupted directory swap). Fails closed on corrupt markers.
    fn probe_local_shard(&self, _index: &str, _key: ShardKey) -> QuorixResult<(bool, Option<u64>)> {
        Ok((false, None))
    }

    /// Discards any existing files or open handle for `key` (including `.recovering`/`.replaced`
    /// directories), creates a fresh empty shard directory, and stamps `history_id`.
    fn reset_empty_shard(&self, index: &str, key: ShardKey, history_id: u64) -> QuorixResult<()> {
        self.on_index_deleted(index, key)?;
        self.on_index_created(index, key)?;
        self.set_local_history_id(index, key, history_id)
    }

    /// Deletes any stale local copy of `key` on disk even when no WAL handle is currently open.
    fn discard_stale_disk_copy(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        self.on_index_deleted(index, key)
    }

    /// Replaces the live directory of a shard by the sealed new one (a crash at any moment
    /// leaves one of the two, and a restart finishes a swap that was started), forgets the
    /// open log of the old copy and opens the new one. Safe to repeat.
    fn install_recovered(&self, _index: &str, _key: ShardKey) -> QuorixResult<RecoveredIndexData> {
        Err(QuorixError::IllegalState {
            reason: "this persistence cannot receive the files of an index".to_owned(),
        })
    }

    /// Reads the files of a shard that a node without a cluster left closed. Changes no more
    /// than a start does. Returns `None` when this persistence cannot do it.
    fn recover_closed_shard(
        &self,
        _meta: &IndexMetadata,
        _key: ShardKey,
        _node: &quorix_common::NodeId,
    ) -> Option<QuorixResult<RecoveredIndexData>> {
        None
    }

    /// Reopens a shard from its durable state on disk after a tragic primary WAL append error.
    /// Returns `None` when this persistence does not support reopening in place.
    fn reopen_shard_data(
        &self,
        _index: &str,
        _key: ShardKey,
    ) -> Option<QuorixResult<RecoveredIndexData>> {
        None
    }

    /// Deletes retired `.qseg` segment files from disk after compaction commits a replacement.
    fn on_segments_retired(
        &self,
        _index: &str,
        _key: ShardKey,
        _ulids: &[SegmentUlid],
    ) -> QuorixResult<()> {
        Ok(())
    }
}
