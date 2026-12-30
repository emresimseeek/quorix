//! Deterministic Simulation Testing (DST) suite for [`SimStorageIo`].
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`), zero OS syscalls, Miri-compatible.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use quorix_common::{PrimaryTerm, QuorixError, QuorixRng, SegmentUlid, SeqNo, SimRng};
use quorix_storage::{
    AlignedBufPool, CommitMeta, GroupCommitConfig, GroupCommitWal, NoPinnedSegments, OpenFlags,
    PAGE_SIZE, QSEG_FORMAT_VERSION, QSEG_MAGIC, QSEG_TRAILER_LEN, QSEG_TRAILER_MAGIC,
    QsegHeaderTrailerVerifier, RandomReadWrite, RetireStats, SIM_PAGE_SIZE, SIM_SECTOR_SIZE,
    SIM_SECTORS_PER_PAGE, SegmentFileRef, ShardCommitManager, SimFaultConfig, SimFaultKind,
    SimFaultOp, SimFaultRule, SimStorageIo, StorageIo, SyncMode, WAL_BLOCK_SIZE, WalRecord,
    WalReplayOptions, WalSegmentPool, WalSegmentPoolConfig, WalWriter, commit_meta_filename,
    commit_meta_temp_filename, crc32c, encode_commit_meta, encode_records, is_orphan_temp_filename,
    is_wal_alloc_temp_filename, recover_shard, replay_wal_dir, wal_alloc_temp_filename,
};
use xxhash_rust::xxh3::Xxh3;

const SEED_COUNT: u64 = if cfg!(miri) { 3 } else { 1000 };

fn run_current_thread<F: std::future::Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("tokio current_thread runtime")
        .block_on(fut)
}

fn build_valid_qseg(ulid: [u8; 16], footer_payload: &[u8]) -> Vec<u8> {
    let footer_offset = PAGE_SIZE;
    let data_end = (footer_offset + footer_payload.len()).next_multiple_of(PAGE_SIZE);
    let file_len = data_end + PAGE_SIZE;
    let mut bytes = vec![0u8; file_len];

    bytes[0..12].copy_from_slice(&QSEG_MAGIC);
    bytes[12..14].copy_from_slice(&QSEG_FORMAT_VERSION.to_le_bytes());
    bytes[16..32].copy_from_slice(&ulid);
    let hdr_crc = crc32c(&bytes[0..60]);
    bytes[60..64].copy_from_slice(&hdr_crc.to_le_bytes());

    bytes[footer_offset..footer_offset + footer_payload.len()].copy_from_slice(footer_payload);
    let mut hasher = Xxh3::new();
    hasher.update(footer_payload);
    let footer_hash = hasher.digest();

    let trl = file_len - QSEG_TRAILER_LEN;
    bytes[trl..trl + 8].copy_from_slice(&(footer_offset as u64).to_le_bytes());
    bytes[trl + 8..trl + 12].copy_from_slice(&(footer_payload.len() as u32).to_le_bytes());
    bytes[trl + 12..trl + 16].copy_from_slice(&QSEG_TRAILER_MAGIC);
    bytes[trl + 16..trl + 24].copy_from_slice(&footer_hash.to_le_bytes());
    bytes
}

async fn write_bytes(
    io: &SimStorageIo,
    buf_pool: &Arc<AlignedBufPool>,
    path: &Path,
    bytes: &[u8],
    sync: SyncMode,
) -> quorix_common::QuorixResult<()> {
    let file = io.open_buffered(path, OpenFlags::create_truncate()).await?;
    let mut offset = 0usize;
    while offset < bytes.len() {
        let mut buf = buf_pool.acquire(PAGE_SIZE);
        let take = (bytes.len() - offset).min(buf.cap());
        buf.copy_from_slice(&bytes[offset..offset + take]);
        let is_last = offset + take == bytes.len();
        let mode = if is_last { sync } else { SyncMode::None };
        let (res, returned) = file.write_at(offset as u64, buf, mode).await;
        drop(returned);
        let written = res?;
        assert_eq!(written, take);
        offset += written;
    }
    if bytes.is_empty() && sync == SyncMode::Dsync {
        file.fsync().await?;
    }
    Ok(())
}

fn make_random_record(
    rng: &mut SimRng,
    seed: u64,
    seq_no: i64,
    term: u64,
    batch_id: u64,
    idx: usize,
    payload_len: usize,
) -> WalRecord {
    let seq = SeqNo::new(seq_no as u64).expect("valid seq_no");
    let pt = PrimaryTerm::new(term);
    let version = rng.gen_range_u64(100) + 1;
    let routing = (rng.gen_range_u64(3) == 0).then(|| format!("r-{}", rng.gen_range_u64(7)));
    let id = format!("s{seed}-b{batch_id}-r{idx}");
    let mut src = vec![0u8; payload_len];
    if !src.is_empty() {
        let fill = (rng.next_u64() & 0xFF) as u8;
        let tag = batch_id.to_le_bytes();
        for (i, byte) in src.iter_mut().enumerate() {
            *byte = fill ^ tag[i % tag.len()] ^ (i as u8);
        }
    }

    match rng.gen_range_u64(5) {
        0 => WalRecord::index(seq, pt, version, routing, id, src),
        1 => WalRecord::create(seq, pt, version, routing, id, src),
        2 => WalRecord::delete(seq, pt, version, routing, id),
        3 => WalRecord::no_op(seq, pt, version),
        _ => WalRecord::mapping(seq, pt, version, src),
    }
}

struct TrackedBatch {
    records: Vec<WalRecord>,
    acked: bool,
    incomplete_continuation: bool,
    start_wal_gen: Option<u64>,
    end_wal_gen: Option<u64>,
}

struct ShardTracker {
    seed: u64,
    next_seq: i64,
    next_batch_id: u64,
    term: u64,
    last_durable_commit_gen: u64,
    last_durable_max_seq: i64,
    next_commit_gen: u64,
    batches: BTreeMap<u64, TrackedBatch>,
    seq_to_batch: BTreeMap<i64, u64>,
    records_by_seq: BTreeMap<i64, WalRecord>,
    committed_segments: Vec<SegmentFileRef>,
    last_acked_seq_before_gen: BTreeMap<u64, i64>,
}

impl ShardTracker {
    fn new(seed: u64) -> Self {
        Self {
            seed,
            next_seq: 0,
            next_batch_id: 1,
            term: 1,
            last_durable_commit_gen: 0,
            last_durable_max_seq: -1,
            next_commit_gen: 1,
            batches: BTreeMap::new(),
            seq_to_batch: BTreeMap::new(),
            records_by_seq: BTreeMap::new(),
            committed_segments: Vec::new(),
            last_acked_seq_before_gen: BTreeMap::new(),
        }
    }

    fn alloc_batch(
        &mut self,
        rng: &mut SimRng,
        count: usize,
        min_payload: usize,
        max_payload_span: usize,
        incomplete_continuation: bool,
    ) -> (u64, Vec<WalRecord>) {
        let batch_id = self.next_batch_id;
        self.next_batch_id += 1;
        let mut records = Vec::with_capacity(count);
        for idx in 0..count {
            let seq = self.next_seq;
            self.next_seq += 1;
            let len = min_payload + (rng.gen_range_u64(max_payload_span.max(1) as u64) as usize);
            let rec = make_random_record(rng, self.seed, seq, self.term, batch_id, idx, len);
            self.seq_to_batch.insert(seq, batch_id);
            self.records_by_seq.insert(seq, rec.clone());
            records.push(rec);
        }
        self.batches.insert(
            batch_id,
            TrackedBatch {
                records: records.clone(),
                acked: false,
                incomplete_continuation,
                start_wal_gen: None,
                end_wal_gen: None,
            },
        );
        (batch_id, records)
    }

    fn mark_acked(&mut self, batch_id: u64, start_wal_gen: u64, end_wal_gen: u64) {
        let batch = self.batches.get_mut(&batch_id).expect("batch exists");
        batch.acked = true;
        batch.start_wal_gen = Some(start_wal_gen);
        batch.end_wal_gen = Some(end_wal_gen);
    }

    fn max_acked_seq(&self) -> i64 {
        self.batches
            .values()
            .filter(|b| b.acked)
            .flat_map(|b| b.records.iter())
            .map(|r| r.seq_no.as_i64())
            .max()
            .unwrap_or(-1)
    }

    fn note_wal_gen_rotated(&mut self, new_wal_gen: u64) {
        let prev_max = self.max_acked_seq();
        self.last_acked_seq_before_gen
            .entry(new_wal_gen)
            .or_insert(prev_max);
    }

    fn max_safe_checkpoint_for_min_wal_gen(&self, min_wal_gen: u64) -> i64 {
        self.last_acked_seq_before_gen
            .get(&min_wal_gen)
            .copied()
            .unwrap_or(self.last_durable_max_seq)
            .max(self.last_durable_max_seq)
    }

    /// Computes the highest safe `min_wal_gen <= requested` that neither retires the start of an
    /// uncheckpointed acked record (`seq_no > checkpoint_seq`) nor splits a cross-`wal_gen`
    /// `CONTINUATION` chain (which would leave an orphan `CONT_MID`/`CONT_END` at offset 0).
    fn safe_min_wal_gen(&self, requested: u64, checkpoint_seq: i64) -> u64 {
        let mut safe = self
            .batches
            .values()
            .filter(|b| b.acked)
            .filter(|b| b.records.iter().any(|r| r.seq_no.as_i64() > checkpoint_seq))
            .filter_map(|b| b.start_wal_gen)
            .fold(requested, u64::min);

        // Fixed-point: never start `min_wal_gen` in the middle of a continuation chain.
        loop {
            let mut lowered = safe;
            for b in self.batches.values() {
                if let (Some(start), Some(end)) = (b.start_wal_gen, b.end_wal_gen)
                    && start < lowered
                    && end >= lowered
                {
                    lowered = start;
                }
            }
            if lowered == safe {
                break;
            }
            safe = lowered;
        }
        safe
    }
}

#[derive(Default)]
struct DstCoverage {
    total_reused_recycled: u64,
    total_continuations: u64,
    total_commits: u64,
    total_torn_pages: usize,
    total_dropped_dirty_pages: usize,
    total_reverted_dir_entries: usize,
    total_faults_injected: u64,
    total_cleaned_tmp_files: usize,
}

async fn assert_no_tmp_files(io: &SimStorageIo, shard_dir: &Path, wal_dir: &Path) {
    let shard_entries = io.read_dir(shard_dir).await.expect("read shard_dir");
    for path in shard_entries {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .expect("utf8 filename");
        assert!(
            !is_orphan_temp_filename(name),
            "leftover shard temp file after recovery: {name}"
        );
    }
    if let Ok(wal_entries) = io.read_dir(wal_dir).await {
        for path in wal_entries {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .expect("utf8 filename");
            assert!(
                !is_orphan_temp_filename(name) && !is_wal_alloc_temp_filename(name),
                "leftover WAL temp file after recovery: {name}"
            );
        }
    }
}

async fn append_incomplete_continuation_across_gen(
    writer: &mut WalWriter<SimStorageIo>,
    tracker: &mut ShardTracker,
    rng: &mut SimRng,
    seg_size: u64,
    coverage: &mut DstCoverage,
) {
    let payload_target = (seg_size as usize) + 1024;
    let batch_id = tracker.next_batch_id;
    tracker.next_batch_id += 1;
    let mut records = Vec::with_capacity(2);
    for idx in 0..2usize {
        let seq_raw = tracker.next_seq;
        tracker.next_seq += 1;
        let fill = (rng.next_u64() & 0xFF) as u8;
        let rec = WalRecord::index(
            SeqNo::new(seq_raw as u64).expect("valid seq_no"),
            PrimaryTerm::new(tracker.term),
            1,
            None,
            format!("s{}-b{batch_id}-cont-{idx}", tracker.seed),
            vec![fill ^ (idx as u8); payload_target / 2 + 128],
        );
        tracker.seq_to_batch.insert(seq_raw, batch_id);
        tracker.records_by_seq.insert(seq_raw, rec.clone());
        records.push(rec);
    }
    tracker.batches.insert(
        batch_id,
        TrackedBatch {
            records: records.clone(),
            acked: false,
            incomplete_continuation: true,
            start_wal_gen: None,
            end_wal_gen: None,
        },
    );
    let encoded_payload = encode_records(&records).expect("encode incomplete payload");
    let mut cursor = writer.cursor();
    let plans = cursor
        .plan_append_frames(tracker.term, records.len() as u32, encoded_payload.len())
        .expect("plan continuation");
    assert!(
        plans.len() >= 2,
        "expected multi-frame continuation plan, got {}",
        plans.len()
    );
    assert!(
        plans.first().expect("first").ctx.wal_gen != plans.last().expect("last").ctx.wal_gen,
        "expected continuation to cross wal_gen boundary"
    );

    // Write every fragment except the final CONT_END using Dsync so the incomplete prefix survives
    // power loss and proves replay discards it atomically.
    let pool = Arc::clone(writer.pool());
    let mut opened_gen = writer.current_wal_gen();
    let mut active_handle = None;

    for plan in &plans[..plans.len() - 1] {
        if plan.ctx.wal_gen != opened_gen {
            let acquired = pool
                .acquire_segment(plan.ctx.wal_gen)
                .await
                .expect("acquire");
            tracker.note_wal_gen_rotated(acquired.wal_gen);
            opened_gen = acquired.wal_gen;
            active_handle = Some(acquired.file);
        }
        let mut buf = pool.buf_pool().acquire(plan.layout.frame_bytes);
        plan.encode_into_aligned_buf(&mut buf, &encoded_payload)
            .expect("encode fragment");
        let (res, returned) = match &active_handle {
            Some(file) => {
                file.write_at(plan.ctx.frame_offset, buf, SyncMode::Dsync)
                    .await
            }
            None => {
                let path = pool.segment_path(plan.ctx.wal_gen);
                let file = pool
                    .io()
                    .open_direct(&path, OpenFlags::read_write())
                    .await
                    .expect("open active");
                let out = file
                    .write_at(plan.ctx.frame_offset, buf, SyncMode::Dsync)
                    .await;
                active_handle = Some(file);
                out
            }
        };
        drop(returned);
        res.expect("write continuation fragment");
    }
    coverage.total_continuations += 1;
}

struct ShardEnv {
    io: SimStorageIo,
    buf_pool: Arc<AlignedBufPool>,
    shard_dir: PathBuf,
    wal_dir: PathBuf,
    shard_uuid: [u8; 16],
}

async fn perform_durable_commit(
    env: &ShardEnv,
    mgr: &ShardCommitManager<SimStorageIo>,
    wal_pool: &WalSegmentPool<SimStorageIo>,
    tracker: &mut ShardTracker,
    min_wal_gen: u64,
    coverage: &mut DstCoverage,
) -> quorix_common::QuorixResult<()> {
    let commit_gen = tracker.next_commit_gen;
    let max_seq_raw = tracker.max_safe_checkpoint_for_min_wal_gen(min_wal_gen);
    if max_seq_raw < 0 {
        return Ok(());
    }
    let min_wal_gen = tracker.safe_min_wal_gen(min_wal_gen, max_seq_raw);

    let mut ulid = [0u8; 16];
    ulid[0..8].copy_from_slice(&tracker.seed.to_be_bytes());
    ulid[8..16].copy_from_slice(&commit_gen.to_be_bytes());

    let seg_name = format!("seg_{commit_gen:04}.qseg");
    let seg_path = env.shard_dir.join(&seg_name);
    let qseg_bytes = build_valid_qseg(ulid, format!("footer-{commit_gen}").as_bytes());
    write_bytes(
        &env.io,
        &env.buf_pool,
        &seg_path,
        &qseg_bytes,
        SyncMode::None,
    )
    .await?;

    let mut seg_ref = SegmentFileRef::new(
        SegmentUlid::from_bytes(ulid),
        seg_name,
        1 + (commit_gen as u32),
        1 + (commit_gen as u32),
        qseg_bytes.len() as u64,
    );
    let mut new_files = vec![seg_path];

    if commit_gen.is_multiple_of(2) {
        let del_name = format!("seg_{commit_gen:04}_1.del");
        let del_path = env.shard_dir.join(&del_name);
        write_bytes(
            &env.io,
            &env.buf_pool,
            &del_path,
            &[0xBB; 64],
            SyncMode::None,
        )
        .await?;
        seg_ref = seg_ref.with_del_filename(del_name, 1);
        new_files.push(del_path);
    }
    if commit_gen.is_multiple_of(3) {
        let qvec_name = format!("seg_{commit_gen:04}.qvec");
        let qvec_path = env.shard_dir.join(&qvec_name);
        write_bytes(
            &env.io,
            &env.buf_pool,
            &qvec_path,
            &[0xCC; 128],
            SyncMode::None,
        )
        .await?;
        seg_ref = seg_ref.with_qvec_filename(qvec_name);
        new_files.push(qvec_path);
    }

    let mut segs = tracker.committed_segments.clone();
    if segs.len() >= 2 {
        segs.remove(0);
    }
    segs.push(seg_ref);

    let seq = SeqNo::new(max_seq_raw as u64).expect("valid seq");
    let meta = CommitMeta::new(
        commit_gen,
        env.shard_uuid,
        PrimaryTerm::new(tracker.term),
        seq,
        seq,
        min_wal_gen,
        segs.clone(),
    );

    mgr.commit_next(&meta, &new_files, Some(wal_pool), &NoPinnedSegments)
        .await?;
    tracker.last_durable_commit_gen = commit_gen;
    tracker.last_durable_max_seq = max_seq_raw;
    tracker.next_commit_gen = commit_gen + 1;
    tracker.committed_segments = segs;
    coverage.total_commits += 1;
    Ok(())
}

async fn verify_recovered_invariants(
    env: &ShardEnv,
    seed: u64,
    cycle: usize,
    tracker: &mut ShardTracker,
    coverage: &mut DstCoverage,
) -> quorix_storage::RecoveredShardState {
    let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&env.buf_pool));
    let state = recover_shard(
        &env.io,
        &env.buf_pool,
        &env.shard_dir,
        &env.wal_dir,
        env.shard_uuid,
        &verifier,
        WalReplayOptions::default(),
    )
    .await
    .unwrap_or_else(|err| panic!("seed {seed} cycle {cycle} recover_shard failed: {err}"));

    coverage.total_cleaned_tmp_files += state.cleaned_tmp_files.len();

    // Invariant 2: zero leftover *.tmp files after recovery.
    assert_no_tmp_files(&env.io, &env.shard_dir, &env.wal_dir).await;

    let recovered_commit_gen = state.commit_meta.as_ref().map_or(0, |m| m.commit_gen);
    let recovered_max_seq = state
        .commit_meta
        .as_ref()
        .map_or(-1, |m| m.max_seq_no.as_i64());
    let recovered_min_wal_gen = state.commit_meta.as_ref().map_or(0, |m| m.min_wal_gen);

    assert!(
        recovered_commit_gen >= tracker.last_durable_commit_gen,
        "seed {seed} cycle {cycle}: durable commit_gen regressed {} < {}",
        recovered_commit_gen,
        tracker.last_durable_commit_gen
    );
    if recovered_commit_gen > tracker.last_durable_commit_gen {
        tracker.last_durable_commit_gen = recovered_commit_gen;
        tracker.last_durable_max_seq = recovered_max_seq;
        tracker.next_commit_gen = recovered_commit_gen + 1;
        if let Some(meta) = &state.commit_meta {
            tracker.committed_segments = meta.segments.clone();
        }
    }

    // Invariant 5 (recycled stale frame check): no entry may originate below min_wal_gen.
    let mut recovered_by_seq: BTreeMap<i64, &WalRecord> = BTreeMap::new();
    for entry in &state.wal_replay.entries {
        assert!(
            entry.start_wal_gen >= recovered_min_wal_gen,
            "seed {seed} cycle {cycle}: stale WAL frame from gen {} < min_wal_gen {}",
            entry.start_wal_gen,
            recovered_min_wal_gen
        );
        for rec in &entry.records {
            let seq = rec.seq_no.as_i64();
            let expected = tracker.records_by_seq.get(&seq).unwrap_or_else(|| {
                panic!("seed {seed} cycle {cycle}: unknown recovered seq_no {seq}")
            });
            assert_eq!(
                rec, expected,
                "seed {seed} cycle {cycle}: silent corruption on seq_no {seq}"
            );
            assert!(
                recovered_by_seq.insert(seq, rec).is_none(),
                "seed {seed} cycle {cycle}: duplicate recovered seq_no {seq}"
            );
        }
    }

    // Invariants 3 & 4: zero lost acked seq_nos and zero partially applied batches/continuations.
    for (batch_id, batch) in &tracker.batches {
        let mut present = 0usize;
        for rec in &batch.records {
            let seq = rec.seq_no.as_i64();
            if recovered_by_seq.contains_key(&seq) {
                present += 1;
            }
            if batch.acked {
                assert!(
                    seq <= recovered_max_seq || recovered_by_seq.contains_key(&seq),
                    "seed {seed} cycle {cycle}: LOST acked seq_no {seq} (batch {batch_id}, start={:?}, end={:?}, recovered_max_seq={recovered_max_seq}, min_wal_gen={recovered_min_wal_gen}, trunc={:?}, segs={:?})",
                    batch.start_wal_gen,
                    batch.end_wal_gen,
                    state.wal_replay.truncation,
                    state.wal_replay.segments,
                );
            }
        }
        if batch.incomplete_continuation {
            assert_eq!(
                present, 0,
                "seed {seed} cycle {cycle}: incomplete continuation batch {batch_id} leaked {present} record(s)"
            );
        } else {
            assert!(
                present == 0 || present == batch.records.len(),
                "seed {seed} cycle {cycle}: partial batch {batch_id} recovered ({present}/{})",
                batch.records.len()
            );
        }
        if present > 0
            && let Some(end_gen) = batch.end_wal_gen
        {
            assert!(
                end_gen >= recovered_min_wal_gen,
                "seed {seed} cycle {cycle}: retired batch {batch_id} from gen {end_gen} < min_wal_gen {recovered_min_wal_gen} replayed"
            );
        }
    }

    state
}

async fn prepare_writer_for_next_cycle(
    io: &SimStorageIo,
    buf_pool: &Arc<AlignedBufPool>,
    wal_pool: &Arc<WalSegmentPool<SimStorageIo>>,
    base_cfg: GroupCommitConfig,
    recovered: &quorix_storage::RecoveredShardState,
) -> WalWriter<SimStorageIo> {
    wal_pool
        .cleanup_orphan_temps()
        .await
        .expect("cleanup wal orphan temps");

    let active = wal_pool.list_active_segments().await.expect("list active");
    let min_wal_gen = recovered.commit_meta.as_ref().map_or(1, |m| m.min_wal_gen);
    let max_existing_gen = active.last().map_or(0, |(g, _)| *g);
    let next_lsn = recovered
        .wal_replay
        .last_lsn
        .map_or(1, |lsn| lsn.saturating_add(1));

    // When replay ended cleanly at a zero tail with no truncation, resume in-place on that segment
    // (if space remains). Otherwise, advance cleanly to a fresh generation strictly past all
    // surviving WAL segment files after zeroing/removing the uncommitted tail.
    if let Some(last_seg) = recovered.wal_replay.segments.last()
        && recovered.wal_replay.truncation.is_none()
        && last_seg.reached_zero_tail
        && last_seg.valid_tail_offset > 0
        && last_seg.valid_tail_offset < base_cfg.segment_size
    {
        return WalWriter::resume(
            Arc::clone(wal_pool),
            base_cfg,
            last_seg.wal_gen,
            last_seg.valid_tail_offset,
            next_lsn,
        )
        .await
        .expect("in-place resume");
    }

    // Remove/zero any torn tail beyond the last committed offset so subsequent recovery passes do
    // not stumble on stale uncommitted frames from the previous cycle.
    if let Some(last_valid_seg) = recovered
        .wal_replay
        .segments
        .iter()
        .rev()
        .find(|s| s.valid_tail_offset > 0 || s.valid_frames > 0)
    {
        let tail_start = last_valid_seg.valid_tail_offset;
        if tail_start < base_cfg.segment_size && last_valid_seg.truncation.is_some() {
            let path = wal_pool.segment_path(last_valid_seg.wal_gen);
            if let Ok(file) = io.open_direct(&path, OpenFlags::read_write()).await {
                let mut offset = tail_start;
                while offset < base_cfg.segment_size {
                    let take = ((base_cfg.segment_size - offset) as usize).min(WAL_BLOCK_SIZE);
                    let mut z = buf_pool.acquire(WAL_BLOCK_SIZE);
                    z.resize(take, 0);
                    let (res, _) = file.write_at(offset, z, SyncMode::None).await;
                    let _ = res;
                    offset += take as u64;
                }
                let _ = file.fsync().await;
            }
        }
        let mut dir_dirty = false;
        for (g, path) in &active {
            if *g > last_valid_seg.wal_gen {
                let _ = io.remove_file(path).await;
                dir_dirty = true;
            }
        }
        if dir_dirty {
            io.fsync_dir(wal_pool.wal_dir()).await.expect("fsync wal");
        }
    } else if !active.is_empty() {
        for (_, path) in &active {
            let _ = io.remove_file(path).await;
        }
        io.fsync_dir(wal_pool.wal_dir()).await.expect("fsync wal");
    }

    let next_wal_gen = max_existing_gen.max(min_wal_gen).saturating_add(1).max(1);
    let active_after = wal_pool.list_active_segments().await.expect("list after");
    let chosen_gen = active_after
        .last()
        .map_or(min_wal_gen.max(1), |(g, _)| g.saturating_add(1))
        .max(next_wal_gen);
    let _ = next_wal_gen;
    WalWriter::open(
        Arc::clone(wal_pool),
        base_cfg
            .with_initial_wal_gen(chosen_gen)
            .with_initial_offset(0)
            .with_initial_lsn(next_lsn),
    )
    .await
    .expect("open next cycle writer")
}

#[test]
fn power_loss_dst_1000_seeds_crash_consistency() {
    let buf_pool = AlignedBufPool::with_capacity(32);
    let mut coverage = DstCoverage::default();

    run_current_thread(async {
        for seed in 0..SEED_COUNT {
            let mut rng = SimRng::from_seed(seed ^ 0xA5A5_5A5A_1234_9876);
            let io = SimStorageIo::new();
            let shard_dir = PathBuf::from("/shard/0");
            let wal_dir = shard_dir.join("wal");
            io.create_dir_all(&wal_dir).expect("create_dir_all");

            let mut shard_uuid = [0u8; 16];
            shard_uuid[0..8].copy_from_slice(&seed.to_le_bytes());
            shard_uuid[8..16].copy_from_slice(&rng.next_u64().to_le_bytes());

            let seg_size = if (seed & 1) == 0 {
                (WAL_BLOCK_SIZE * 4) as u64
            } else {
                (WAL_BLOCK_SIZE * 8) as u64
            };
            let max_frame_bytes = if (seed & 2) == 0 {
                WAL_BLOCK_SIZE
            } else {
                WAL_BLOCK_SIZE * 2
            };
            let max_recycled = if (seed & 4) == 0 { 2 } else { 3 };

            let wal_pool = Arc::new(
                WalSegmentPool::new(
                    Arc::new(io.clone()),
                    Arc::clone(&buf_pool),
                    wal_dir.clone(),
                    WalSegmentPoolConfig::default()
                        .with_segment_size(seg_size)
                        .with_max_recycled_segments(max_recycled),
                )
                .expect("wal pool"),
            );
            let base_cfg = GroupCommitConfig::new(shard_uuid)
                .with_segment_size(seg_size)
                .with_max_frame_bytes(max_frame_bytes);

            let env = ShardEnv {
                io: io.clone(),
                buf_pool: Arc::clone(&buf_pool),
                shard_dir: shard_dir.clone(),
                wal_dir: wal_dir.clone(),
                shard_uuid,
            };

            let mut tracker = ShardTracker::new(seed);
            let mut writer = WalWriter::open(Arc::clone(&wal_pool), base_cfg)
                .await
                .expect("open writer");
            tracker.note_wal_gen_rotated(writer.current_wal_gen());

            let mut commit_mgr = ShardCommitManager::new(
                Arc::new(io.clone()),
                Arc::clone(&buf_pool),
                shard_dir.clone(),
                shard_uuid,
                None,
            );

            for cycle in 0..2usize {
                let mode = (seed + (cycle as u64)) % 6;

                // Baseline standalone batches (possibly rotating across segments).
                let batch_count = 2 + (rng.gen_range_u64(3) as usize);
                for _ in 0..batch_count {
                    if rng.gen_range_u64(4) == 0 {
                        tracker.term += 1;
                    }
                    let prev_gen = writer.current_wal_gen();
                    let rec_count = 1 + (rng.gen_range_u64(3) as usize);
                    let (batch_id, recs) =
                        tracker.alloc_batch(&mut rng, rec_count, 20, 1200, false);
                    let receipt = writer
                        .append_records(tracker.term, &recs)
                        .await
                        .expect("baseline append");
                    if receipt.end_wal_gen > prev_gen {
                        for g in (prev_gen + 1)..=receipt.end_wal_gen {
                            tracker.note_wal_gen_rotated(g);
                        }
                    }
                    tracker.mark_acked(batch_id, receipt.start_wal_gen, receipt.end_wal_gen);
                    if receipt.frame_count > 1 {
                        coverage.total_continuations += 1;
                    }
                }

                // Periodically commit + retire/recycle WAL segments before crash point.
                let cur_gen = writer.current_wal_gen();
                if cur_gen >= 2 || mode == 5 {
                    let min_gen = cur_gen;
                    perform_durable_commit(
                        &env,
                        &commit_mgr,
                        &wal_pool,
                        &mut tracker,
                        min_gen,
                        &mut coverage,
                    )
                    .await
                    .expect("pre-crash commit");
                }

                match mode {
                    0 => {
                        // Un-fsynced in-flight standalone WAL tail write.
                        let (_batch_id, recs) = tracker.alloc_batch(&mut rng, 1, 64, 512, false);
                        let payload = encode_records(&recs).expect("encode tail");
                        let mut cursor = writer.cursor();
                        let plans = cursor
                            .plan_append_frames(tracker.term, recs.len() as u32, payload.len())
                            .expect("plan tail");
                        let plan = &plans[0];
                        let tail_path = wal_pool.segment_path(plan.ctx.wal_gen);
                        let file = if plan.ctx.wal_gen == writer.current_wal_gen() {
                            io.open_direct(&tail_path, OpenFlags::read_write())
                                .await
                                .expect("open active tail")
                        } else {
                            wal_pool
                                .acquire_segment(plan.ctx.wal_gen)
                                .await
                                .expect("acquire tail seg")
                                .file
                        };
                        let mut buf = buf_pool.acquire(plan.layout.frame_bytes);
                        plan.encode_into_aligned_buf(&mut buf, &payload)
                            .expect("encode tail buf");
                        let (res, _) = file
                            .write_at(plan.ctx.frame_offset, buf, SyncMode::None)
                            .await;
                        res.expect("un-fsynced tail write");
                    }
                    1 => {
                        // Cross-wal_gen CONTINUATION chain truncated before CONT_END.
                        append_incomplete_continuation_across_gen(
                            &mut writer,
                            &mut tracker,
                            &mut rng,
                            seg_size,
                            &mut coverage,
                        )
                        .await;
                    }
                    2 => {
                        // Crash during WAL segment allocation (wal_alloc_*.tmp) / recycle.
                        let tmp_path =
                            wal_dir.join(wal_alloc_temp_filename(seed * 10 + cycle as u64 + 1));
                        let tmp_file = io
                            .open_direct(&tmp_path, OpenFlags::create_truncate())
                            .await
                            .expect("open wal tmp");
                        io.preallocate_zeroed(&tmp_file, seg_size)
                            .await
                            .expect("prealloc tmp");
                        if rng.gen_range_u64(2) == 0 {
                            tmp_file.fsync().await.expect("fsync wal tmp");
                            io.fsync_dir(&wal_dir).await.expect("fsync wal dir");
                        }
                        // Also append a batch that forces recycling if available.
                        let prev_gen = writer.current_wal_gen();
                        let (batch_id, recs) =
                            tracker.alloc_batch(&mut rng, 1, (seg_size / 2) as usize, 128, false);
                        let receipt = writer
                            .append_records(tracker.term, &recs)
                            .await
                            .expect("recycle append");
                        if receipt.end_wal_gen > prev_gen {
                            for g in (prev_gen + 1)..=receipt.end_wal_gen {
                                tracker.note_wal_gen_rotated(g);
                            }
                        }
                        tracker.mark_acked(batch_id, receipt.start_wal_gen, receipt.end_wal_gen);
                    }
                    3 => {
                        // Crash at varied sub-steps of .qmeta commit protocol.
                        let commit_gen = tracker.next_commit_gen;
                        let req_min_wal_gen = writer.current_wal_gen();
                        let max_seq_raw = tracker
                            .max_safe_checkpoint_for_min_wal_gen(req_min_wal_gen)
                            .max(0);
                        let safe_min_wal_gen =
                            tracker.safe_min_wal_gen(req_min_wal_gen, max_seq_raw);
                        let mut ulid = [0u8; 16];
                        ulid[0..8].copy_from_slice(&seed.to_le_bytes());
                        ulid[8..16].copy_from_slice(&(commit_gen + 50).to_le_bytes());
                        let seg_name = format!("seg_stage_{commit_gen:04}.qseg");
                        let seg_path = shard_dir.join(&seg_name);
                        let qseg_bytes = build_valid_qseg(ulid, b"staged-footer");
                        let seg_ref = SegmentFileRef::new(
                            SegmentUlid::from_bytes(ulid),
                            seg_name,
                            1,
                            1,
                            qseg_bytes.len() as u64,
                        );
                        let meta = CommitMeta::new(
                            commit_gen,
                            shard_uuid,
                            PrimaryTerm::new(tracker.term),
                            SeqNo::new(max_seq_raw as u64).expect("seq"),
                            SeqNo::new(max_seq_raw as u64).expect("seq"),
                            safe_min_wal_gen,
                            vec![seg_ref],
                        );
                        let encoded = encode_commit_meta(&meta).expect("encode meta");
                        let tmp_path = shard_dir.join(commit_meta_temp_filename(commit_gen));
                        let final_path = shard_dir.join(commit_meta_filename(commit_gen));
                        let step = rng.gen_range_u64(4);
                        match step {
                            0 => {
                                write_bytes(&io, &buf_pool, &seg_path, &qseg_bytes, SyncMode::None)
                                    .await
                                    .expect("unfsynced seg");
                                write_bytes(&io, &buf_pool, &tmp_path, &encoded, SyncMode::None)
                                    .await
                                    .expect("unfsynced tmp");
                            }
                            1 => {
                                write_bytes(
                                    &io,
                                    &buf_pool,
                                    &seg_path,
                                    &qseg_bytes,
                                    SyncMode::Dsync,
                                )
                                .await
                                .expect("dsync seg");
                                write_bytes(&io, &buf_pool, &tmp_path, &encoded, SyncMode::Dsync)
                                    .await
                                    .expect("dsync tmp");
                                io.fsync_dir(&shard_dir).await.expect("fsync tmp entry");
                            }
                            2 => {
                                write_bytes(
                                    &io,
                                    &buf_pool,
                                    &seg_path,
                                    &qseg_bytes,
                                    SyncMode::Dsync,
                                )
                                .await
                                .expect("dsync seg");
                                write_bytes(&io, &buf_pool, &tmp_path, &encoded, SyncMode::Dsync)
                                    .await
                                    .expect("dsync tmp");
                                io.atomic_rename(&tmp_path, &final_path)
                                    .await
                                    .expect("rename without fsync_dir");
                            }
                            _ => {
                                // Durable commit plus stray orphan temp file.
                                let stray = shard_dir.join("stray_flush.qseg.tmp");
                                write_bytes(&io, &buf_pool, &stray, b"partial", SyncMode::Dsync)
                                    .await
                                    .expect("stray");
                                io.fsync_dir(&shard_dir).await.expect("fsync stray");
                                perform_durable_commit(
                                    &env,
                                    &commit_mgr,
                                    &wal_pool,
                                    &mut tracker,
                                    writer.current_wal_gen(),
                                    &mut coverage,
                                )
                                .await
                                .expect("commit with stray");
                            }
                        }
                    }
                    4 => {
                        // Seeded probabilistic EIO / ENOSPC faults during WAL append & commit.
                        let cfg = SimFaultConfig::new(seed.wrapping_mul(31) + cycle as u64 + 7)
                            .with_write_eio_ppm(250_000)
                            .with_write_enospc_ppm(250_000)
                            .with_fsync_eio_ppm(200_000)
                            .with_rename_eio_ppm(200_000)
                            .with_fsync_dir_eio_ppm(200_000);
                        io.set_fault_config(cfg);

                        let mut failed_wal = false;
                        for _ in 0..3 {
                            let prev_gen = writer.current_wal_gen();
                            let (batch_id, recs) =
                                tracker.alloc_batch(&mut rng, 1, 128, 1024, false);
                            match writer.append_records(tracker.term, &recs).await {
                                Ok(receipt) => {
                                    if receipt.end_wal_gen > prev_gen {
                                        for g in (prev_gen + 1)..=receipt.end_wal_gen {
                                            tracker.note_wal_gen_rotated(g);
                                        }
                                    }
                                    tracker.mark_acked(
                                        batch_id,
                                        receipt.start_wal_gen,
                                        receipt.end_wal_gen,
                                    );
                                }
                                Err(err) => {
                                    assert!(matches!(
                                        err,
                                        QuorixError::Io { .. }
                                            | QuorixError::ServiceUnavailable { .. }
                                    ));
                                    failed_wal = true;
                                    break;
                                }
                            }
                        }
                        if !failed_wal {
                            let min_gen = writer.current_wal_gen();
                            if let Err(err) = perform_durable_commit(
                                &env,
                                &commit_mgr,
                                &wal_pool,
                                &mut tracker,
                                min_gen,
                                &mut coverage,
                            )
                            .await
                            {
                                assert!(matches!(err, QuorixError::Io { .. }));
                            }
                        }
                        coverage.total_faults_injected += io.stats().faults_injected;
                        io.clear_faults();
                    }
                    _ => {
                        // Mode 5: Recycled stale-frame pressure + mixed frame sizes + continuation.
                        for _ in 0..3 {
                            let prev_gen = writer.current_wal_gen();
                            let big = rng.gen_range_u64(3) == 0;
                            let span = if big { max_frame_bytes + 512 } else { 256 };
                            let (batch_id, recs) =
                                tracker.alloc_batch(&mut rng, 1, span, 256, false);
                            let receipt = writer
                                .append_records(tracker.term, &recs)
                                .await
                                .expect("mode 5 append");
                            if receipt.end_wal_gen > prev_gen {
                                for g in (prev_gen + 1)..=receipt.end_wal_gen {
                                    tracker.note_wal_gen_rotated(g);
                                }
                            }
                            tracker.mark_acked(
                                batch_id,
                                receipt.start_wal_gen,
                                receipt.end_wal_gen,
                            );
                            if receipt.frame_count > 1 {
                                coverage.total_continuations += 1;
                            }
                        }
                        // Commit and retire old generations so recycled segments hold stale frames.
                        perform_durable_commit(
                            &env,
                            &commit_mgr,
                            &wal_pool,
                            &mut tracker,
                            writer.current_wal_gen(),
                            &mut coverage,
                        )
                        .await
                        .expect("mode 5 commit");

                        // Write one small frame (may reuse a stale recycled file) + rotate early.
                        let prev_gen = writer.current_wal_gen();
                        let (b1, r1) = tracker.alloc_batch(&mut rng, 1, 64, 64, false);
                        let rec1 = writer
                            .append_records(tracker.term, &r1)
                            .await
                            .expect("mode 5 post-retire 1");
                        if rec1.end_wal_gen > prev_gen {
                            for g in (prev_gen + 1)..=rec1.end_wal_gen {
                                tracker.note_wal_gen_rotated(g);
                            }
                        }
                        tracker.mark_acked(b1, rec1.start_wal_gen, rec1.end_wal_gen);

                        let prev_gen2 = writer.current_wal_gen();
                        let (b2, r2) =
                            tracker.alloc_batch(&mut rng, 1, max_frame_bytes - 128, 64, false);
                        let rec2 = writer
                            .append_records(tracker.term, &r2)
                            .await
                            .expect("mode 5 post-retire 2");
                        if rec2.end_wal_gen > prev_gen2 {
                            for g in (prev_gen2 + 1)..=rec2.end_wal_gen {
                                tracker.note_wal_gen_rotated(g);
                            }
                        }
                        tracker.mark_acked(b2, rec2.start_wal_gen, rec2.end_wal_gen);
                    }
                }

                // Inject deterministic power loss for this seed & cycle!
                let crash_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (cycle as u64 + 1);
                let report = io.simulate_power_loss(crash_seed);
                coverage.total_torn_pages += report.torn_pages;
                coverage.total_dropped_dirty_pages += report.dropped_dirty_pages;
                coverage.total_reverted_dir_entries += report.reverted_dir_entries;

                drop(writer);
                let recovered =
                    verify_recovered_invariants(&env, seed, cycle, &mut tracker, &mut coverage)
                        .await;

                coverage.total_reused_recycled += wal_pool.stats().reused_recycled;

                if cycle == 0 {
                    writer = prepare_writer_for_next_cycle(
                        &io, &buf_pool, &wal_pool, base_cfg, &recovered,
                    )
                    .await;
                    commit_mgr = ShardCommitManager::new(
                        Arc::new(io.clone()),
                        Arc::clone(&buf_pool),
                        shard_dir.clone(),
                        shard_uuid,
                        recovered.commit_meta.as_ref().map(|m| m.commit_gen),
                    );
                } else {
                    break;
                }
            }

            assert_eq!(
                buf_pool.stats().checked_out,
                0,
                "seed {seed} leaked AlignedBuf handles"
            );
        }
    });

    #[cfg(miri)]
    {
        let _ = coverage;
    }
    #[cfg(not(miri))]
    {
        assert!(
            coverage.total_reused_recycled > 0,
            "expected WAL segment recycling to occur across DST seeds"
        );
        assert!(
            coverage.total_continuations > 0,
            "expected multi-frame CONTINUATION chains across DST seeds"
        );
        assert!(
            coverage.total_commits > 0,
            "expected durable commits across DST seeds"
        );
        assert!(
            coverage.total_torn_pages > 0,
            "expected 512B torn pages across DST seeds"
        );
        assert!(
            coverage.total_dropped_dirty_pages > 0,
            "expected dropped dirty pages across DST seeds"
        );
        assert!(
            coverage.total_reverted_dir_entries > 0,
            "expected reverted un-fsynced directory entries across DST seeds"
        );
        assert!(
            coverage.total_cleaned_tmp_files > 0,
            "expected orphan temp cleanup across DST seeds"
        );
        assert!(
            coverage.total_faults_injected > 0,
            "expected EIO/ENOSPC faults across DST seeds"
        );

        eprintln!(
            "[sim_storage_dst] {SEED_COUNT} seeds passed \
             (reused={}, cont={}, commits={}, torn_pages={}, dropped_pages={}, reverted_dirs={}, faults={}, cleaned_tmp={})",
            coverage.total_reused_recycled,
            coverage.total_continuations,
            coverage.total_commits,
            coverage.total_torn_pages,
            coverage.total_dropped_dirty_pages,
            coverage.total_reverted_dir_entries,
            coverage.total_faults_injected,
            coverage.total_cleaned_tmp_files,
        );
    }
}

#[test]
fn negative_self_test_fsync_dir_omission_detected_on_power_loss() {
    let buf_pool = AlignedBufPool::with_capacity(8);
    let shard_dir = PathBuf::from("/shard/fsyncgate");
    let wal_dir = shard_dir.join("wal");
    let shard_uuid = [0x51; 16];

    run_current_thread(async {
        let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));

        for seed in 0..if cfg!(miri) { 3 } else { 16u64 } {
            let io = SimStorageIo::new();
            io.create_dir_all(&wal_dir).expect("mkdir");
            let mgr = ShardCommitManager::new(
                Arc::new(io.clone()),
                Arc::clone(&buf_pool),
                shard_dir.clone(),
                shard_uuid,
                None,
            );

            // Commit gen 1 properly (with fsync_dir).
            let ulid1 = [0x11; 16];
            let seg1 = build_valid_qseg(ulid1, b"gen1");
            let seg1_path = shard_dir.join("seg_1.qseg");
            write_bytes(&io, &buf_pool, &seg1_path, &seg1, SyncMode::None)
                .await
                .expect("write seg1");
            let meta1 = CommitMeta::new(
                1,
                shard_uuid,
                PrimaryTerm::new(1),
                SeqNo::new(10).expect("seq"),
                SeqNo::new(10).expect("seq"),
                0,
                vec![SegmentFileRef::new(
                    SegmentUlid::from_bytes(ulid1),
                    "seg_1.qseg",
                    1,
                    1,
                    seg1.len() as u64,
                )],
            );
            mgr.commit_next(&meta1, &[seg1_path], None, &NoPinnedSegments)
                .await
                .expect("commit 1");

            // Buggy gen 2 commit: fsync seg_2 and .tmp, atomic_rename to .qmeta, OMIT fsync_dir!
            let ulid2 = [0x22; 16];
            let seg2 = build_valid_qseg(ulid2, b"gen2");
            let seg2_path = shard_dir.join("seg_2.qseg");
            write_bytes(&io, &buf_pool, &seg2_path, &seg2, SyncMode::Dsync)
                .await
                .expect("write+fsync seg2");
            let meta2 = CommitMeta::new(
                2,
                shard_uuid,
                PrimaryTerm::new(1),
                SeqNo::new(20).expect("seq"),
                SeqNo::new(20).expect("seq"),
                0,
                vec![SegmentFileRef::new(
                    SegmentUlid::from_bytes(ulid2),
                    "seg_2.qseg",
                    2,
                    2,
                    seg2.len() as u64,
                )],
            );
            let tmp2 = shard_dir.join(commit_meta_temp_filename(2));
            let final2 = shard_dir.join(commit_meta_filename(2));
            write_bytes(
                &io,
                &buf_pool,
                &tmp2,
                &encode_commit_meta(&meta2).expect("encode"),
                SyncMode::Dsync,
            )
            .await
            .expect("write+fsync tmp2");
            io.atomic_rename(&tmp2, &final2)
                .await
                .expect("rename without fsync_dir");

            // Visible pre-crash.
            let pre_entries = io.read_dir(&shard_dir).await.expect("pre read_dir");
            assert!(pre_entries.contains(&final2));

            // Crash deterministically drops un-fsynced directory entry commit_2.qmeta!
            let report = io.simulate_power_loss(seed);
            assert!(report.reverted_dir_entries >= 1);

            let recovered = recover_shard(
                &io,
                &buf_pool,
                &shard_dir,
                &wal_dir,
                shard_uuid,
                &verifier,
                WalReplayOptions::default(),
            )
            .await
            .expect("recover gen 1");
            assert_eq!(
                recovered.commit_meta.as_ref().map(|m| m.commit_gen),
                Some(1),
                "seed {seed}: fsync_dir omission MUST lose commit gen 2"
            );
        }

        // Companion check: omitting file fsync() when directory entry IS fsync_dir'd loses file data.
        let mut saw_data_loss = false;
        for seed in 0..32u64 {
            let io = SimStorageIo::new();
            let dir = PathBuf::from("/data");
            io.create_dir_all(&dir).expect("mkdir");
            let p = dir.join("unfsynced.dat");
            let f = io
                .open_direct(&p, OpenFlags::create_new())
                .await
                .expect("open");
            io.fsync_dir(&dir).await.expect("fsync_dir");

            let mut buf = buf_pool.acquire(SIM_PAGE_SIZE);
            buf.resize(SIM_PAGE_SIZE, 0x7E);
            let (res, _) = f.write_at(0, buf, SyncMode::None).await;
            assert_eq!(res.expect("write"), SIM_PAGE_SIZE);
            drop(f);

            let _ = io.simulate_power_loss(seed);
            let bytes = io.snapshot_files().remove(&p).expect("file entry survived");
            if bytes != vec![0x7E; SIM_PAGE_SIZE] {
                saw_data_loss = true;
            }
            // The interpreter is slow: one example is enough there.
            if cfg!(miri) && saw_data_loss {
                break;
            }
        }
        assert!(
            saw_data_loss,
            "expected omitting file fsync() to lose or tear written bytes across seeds"
        );
    });
}

#[test]
fn sim_storage_io_conformance_and_fault_injection() {
    let io = SimStorageIo::new();
    let pool = AlignedBufPool::with_capacity(16);
    let dir = PathBuf::from("/conf");
    io.create_dir_all(&dir).expect("create_dir_all");

    run_current_thread(async {
        // Missing dir returns not-found Io error.
        assert!(matches!(
            io.read_dir(Path::new("/nonexistent")).await,
            Err(QuorixError::Io { reason, .. }) if reason.to_ascii_lowercase().contains("no such file or directory")
        ));

        // OpenFlags semantics.
        let dup = dir.join("dup.qseg");
        let f = io
            .open_buffered(&dup, OpenFlags::create_new())
            .await
            .expect("create_new");
        drop(f);
        assert!(matches!(
            io.open_buffered(&dup, OpenFlags::create_new()).await,
            Err(QuorixError::Io { .. })
        ));
        assert!(matches!(
            io.open_buffered(&dir.join("missing.bin"), OpenFlags::read_only())
                .await,
            Err(QuorixError::Io { .. })
        ));
        io.fsync_dir(&dir).await.expect("fsync dup");
        io.remove_file(&dup).await.expect("remove dup");
        assert!(matches!(
            io.remove_file(&dup).await,
            Err(QuorixError::Io { .. })
        ));
        // Un-fsynced remove_file reverts on power loss!
        let _ = io.simulate_power_loss(1);
        assert!(io.read_dir(&dir).await.expect("read_dir").contains(&dup));
        io.remove_file(&dup).await.expect("remove dup again");
        io.fsync_dir(&dir).await.expect("fsync remove");

        // Preallocate grow/shrink/zero, write_at(None/Dsync), fsync, read_at, read_batch.
        let tmp = dir.join("seg.qseg.tmp");
        let final_path = dir.join("seg.qseg");
        let file = io
            .open_buffered(&tmp, OpenFlags::create_truncate())
            .await
            .expect("open");
        io.preallocate_zeroed(&file, (SIM_PAGE_SIZE * 4) as u64)
            .await
            .expect("prealloc 4 pages");
        assert_eq!(file.len().await.expect("len"), (SIM_PAGE_SIZE * 4) as u64);

        let mut sentinel = pool.acquire(SIM_PAGE_SIZE);
        sentinel.resize(SIM_PAGE_SIZE, 0xCC);
        let (wr, _) = file.write_at(0, sentinel, SyncMode::None).await;
        assert_eq!(wr.expect("write sentinel"), SIM_PAGE_SIZE);

        io.preallocate_zeroed(&file, (SIM_PAGE_SIZE * 2) as u64)
            .await
            .expect("shrink prealloc");
        assert_eq!(
            file.len().await.expect("shrunk len"),
            (SIM_PAGE_SIZE * 2) as u64
        );
        let (zr, zbuf) = file
            .read_at(0, SIM_PAGE_SIZE, pool.acquire(SIM_PAGE_SIZE))
            .await;
        assert_eq!(zr.expect("read zeroed"), SIM_PAGE_SIZE);
        assert!(zbuf.iter().all(|&b| b == 0));
        drop(zbuf);

        let mut msg = pool.acquire(SIM_PAGE_SIZE);
        msg.write_from_slice(b"hello-sim-storage-io").expect("fits");
        let (mw, _) = file.write_at(0, msg, SyncMode::Dsync).await;
        assert_eq!(mw.expect("dsync write"), 20);
        file.fsync().await.expect("fsync");

        let (ro, rbuf) = file.read_at(6, 11, pool.acquire(SIM_PAGE_SIZE)).await;
        assert_eq!(ro.expect("read unaligned"), 11);
        assert_eq!(rbuf.as_slice(), b"sim-storage");
        drop(rbuf);

        let (eof, ebuf) = file.read_at(99999, 16, pool.acquire(SIM_PAGE_SIZE)).await;
        assert_eq!(eof.expect("eof"), 0);
        assert!(ebuf.is_empty());
        drop(ebuf);

        let (zlen, zlen_buf) = file.read_at(0, 0, pool.acquire(SIM_PAGE_SIZE)).await;
        assert_eq!(zlen.expect("len 0"), 0);
        assert!(zlen_buf.is_empty());
        drop(zlen_buf);

        let (over, over_buf) = file
            .read_at(0, SIM_PAGE_SIZE + 1, pool.acquire(SIM_PAGE_SIZE))
            .await;
        assert!(matches!(over, Err(QuorixError::IllegalArgument { .. })));
        drop(over_buf);

        let batch = file
            .read_batch(vec![
                (0, 5, pool.acquire(SIM_PAGE_SIZE)),
                (18, 2, pool.acquire(SIM_PAGE_SIZE)),
            ])
            .await;
        assert_eq!(batch[0].1.as_slice(), b"hello");
        assert_eq!(batch[1].1.as_slice(), b"io");
        drop(batch);

        // Overwrite rename + fsync_dir + MmapSlice::Memory.
        io.atomic_rename(&tmp, &final_path).await.expect("rename");
        io.fsync_dir(&dir).await.expect("fsync_dir");
        let mapped = io.mmap_read_only(&final_path).await.expect("mmap");
        assert!(!mapped.is_mmap());
        assert_eq!(&mapped[..20], b"hello-sim-storage-io");
        assert_eq!(mapped.len(), SIM_PAGE_SIZE * 2);

        let empty = dir.join("empty.bin");
        let ef = io
            .open_buffered(&empty, OpenFlags::create_new())
            .await
            .expect("empty");
        ef.fsync().await.expect("fsync empty");
        drop(ef);
        let empty_mapped = io.mmap_read_only(&empty).await.expect("mmap empty");
        assert!(!empty_mapped.is_mmap());
        assert!(empty_mapped.is_empty());

        // Snapshot APIs.
        assert_eq!(io.snapshot_files().len(), 2);
        assert_eq!(io.snapshot_durable_files().len(), 1);
        io.fsync_dir(&dir).await.expect("fsync empty entry");
        assert_eq!(io.snapshot_durable_files().len(), 2);

        // One-shot & path-filtered EIO / ENOSPC fault injection on all ops.
        let rw = io
            .open_buffered(&final_path, OpenFlags::read_write())
            .await
            .expect("rw");
        io.inject_fault(SimFaultRule::one_shot(SimFaultOp::ReadAt, SimFaultKind::Io));
        let (re, rb) = rw.read_at(0, 8, pool.acquire(SIM_PAGE_SIZE)).await;
        assert!(matches!(re, Err(QuorixError::Io { .. })));
        assert!(rb.is_empty());
        drop(rb);

        io.inject_fault(SimFaultRule::one_shot(
            SimFaultOp::WriteAt,
            SimFaultKind::NoSpace,
        ));
        let mut wb = pool.acquire(SIM_PAGE_SIZE);
        wb.resize(16, 0xAA);
        let (we, wb_back) = rw.write_at(0, wb, SyncMode::Dsync).await;
        assert!(matches!(we, Err(QuorixError::Io { reason, .. }) if reason.contains("ENOSPC")));
        assert_eq!(wb_back.len(), 16);
        drop(wb_back);
        // Failed ENOSPC write must NOT overwrite durable bytes.
        assert_eq!(&io.snapshot_durable_files()[&final_path][..5], b"hello");

        io.inject_fault(
            SimFaultRule::one_shot(SimFaultOp::Fsync, SimFaultKind::Io)
                .with_path_filter("seg.qseg"),
        );
        assert!(matches!(rw.fsync().await, Err(QuorixError::Io { .. })));

        io.inject_fault(SimFaultRule::one_shot(
            SimFaultOp::PreallocateZeroed,
            SimFaultKind::NoSpace,
        ));
        assert!(matches!(
            io.preallocate_zeroed(&rw, 4096).await,
            Err(QuorixError::Io { reason, .. }) if reason.contains("ENOSPC")
        ));

        io.inject_fault(SimFaultRule::one_shot(
            SimFaultOp::AtomicRename,
            SimFaultKind::Io,
        ));
        assert!(matches!(
            io.atomic_rename(&final_path, &dir.join("moved.qseg")).await,
            Err(QuorixError::Io { .. })
        ));

        io.inject_fault(SimFaultRule::one_shot(
            SimFaultOp::FsyncDir,
            SimFaultKind::Io,
        ));
        assert!(matches!(
            io.fsync_dir(&dir).await,
            Err(QuorixError::Io { .. })
        ));

        // Probabilistic config determinism & clear_faults().
        io.set_fault_config(SimFaultConfig::new(77).with_read_eio_ppm(1_000_000));
        let (pe, _) = rw.read_at(0, 8, pool.acquire(SIM_PAGE_SIZE)).await;
        assert!(matches!(pe, Err(QuorixError::Io { .. })));
        io.clear_faults();
        let (ok_r, ok_b) = rw.read_at(0, 5, pool.acquire(SIM_PAGE_SIZE)).await;
        assert_eq!(ok_r.expect("read after clear_faults"), 5);
        assert_eq!(ok_b.as_slice(), b"hello");
        drop(ok_b);

        let stats = io.stats();
        assert!(stats.opens > 0);
        assert!(stats.reads > 0);
        assert_eq!(stats.read_batches, 1);
        assert!(stats.writes > 0);
        assert!(stats.dsync_writes > 0);
        assert!(stats.fsyncs > 0);
        assert!(stats.fsync_dirs > 0);
        assert!(stats.preallocates > 0);
        assert!(stats.renames > 0);
        assert!(stats.removes > 0);
        assert_eq!(stats.mmaps, 2);
        assert_eq!(stats.faults_injected, 7);
        assert_eq!(pool.stats().checked_out, 0);
    });
}

#[test]
fn sim_storage_io_determinism_torn_512b_sectors_and_block_reordering() {
    async fn setup(io: &SimStorageIo, pool: &Arc<AlignedBufPool>) -> PathBuf {
        let dir = PathBuf::from("/torn");
        io.create_dir_all(&dir).expect("mkdir");
        let path = dir.join("blocks.bin");
        let file = io
            .open_direct(&path, OpenFlags::create_new())
            .await
            .expect("open");
        io.fsync_dir(&dir).await.expect("fsync_dir");

        // Durable baseline: 4 pages filled with 0x11.
        for p in 0..4u64 {
            let mut b = pool.acquire(SIM_PAGE_SIZE);
            b.resize(SIM_PAGE_SIZE, 0x11);
            let (r, _) = file
                .write_at(p * SIM_PAGE_SIZE as u64, b, SyncMode::None)
                .await;
            assert_eq!(r.expect("base write"), SIM_PAGE_SIZE);
        }
        file.fsync().await.expect("fsync baseline");

        // Dirty overwrite: 4 pages filled with 0x99 (NOT fsynced!).
        for p in 0..4u64 {
            let mut b = pool.acquire(SIM_PAGE_SIZE);
            b.resize(SIM_PAGE_SIZE, 0x99);
            let (r, _) = file
                .write_at(p * SIM_PAGE_SIZE as u64, b, SyncMode::None)
                .await;
            assert_eq!(r.expect("dirty write"), SIM_PAGE_SIZE);
        }
        path
    }

    let pool = AlignedBufPool::with_capacity(8);

    run_current_thread(async {
        // Exact determinism across two independent SimStorageIo instances.
        let io_a = SimStorageIo::new();
        let io_b = SimStorageIo::new();
        let path_a = setup(&io_a, &pool).await;
        let _path_b = setup(&io_b, &pool).await;
        let rep_a = io_a.simulate_power_loss(0xDEAD_BEEF_1234);
        let rep_b = io_b.simulate_power_loss(0xDEAD_BEEF_1234);
        assert_eq!(rep_a, rep_b);
        assert_eq!(io_a.snapshot_files(), io_b.snapshot_files());
        let _ = path_a;

        // Across 64 seeds, observe full drop, full persist, 512B-homogeneous torn blocks, and
        // out-of-order block persistence (e.g., later page persisted while earlier page dropped/torn).
        let mut saw_full_drop = false;
        let mut saw_full_persist = false;
        let mut saw_torn_512b = false;
        let mut saw_reordered_blocks = false;

        for seed in 0..64u64 {
            let io = SimStorageIo::new();
            let path = setup(&io, &pool).await;
            let report = io.simulate_power_loss(seed);
            let data = io.snapshot_files().remove(&path).expect("file survived");
            assert_eq!(data.len(), SIM_PAGE_SIZE * 4);

            let mut page_states = [0u8; 4]; // 0 = old, 1 = new, 2 = torn
            for (p, state_slot) in page_states.iter_mut().enumerate() {
                let page = &data[p * SIM_PAGE_SIZE..(p + 1) * SIM_PAGE_SIZE];
                if page.iter().all(|&b| b == 0x11) {
                    *state_slot = 0;
                    saw_full_drop = true;
                } else if page.iter().all(|&b| b == 0x99) {
                    *state_slot = 1;
                    saw_full_persist = true;
                } else {
                    *state_slot = 2;
                    saw_torn_512b = true;
                    // Every 512B sector inside a torn page must be purely old (0x11) or new (0x99).
                    for sector in 0..SIM_SECTORS_PER_PAGE {
                        let s = &page[sector * SIM_SECTOR_SIZE..(sector + 1) * SIM_SECTOR_SIZE];
                        assert!(
                            s.iter().all(|&b| b == 0x11) || s.iter().all(|&b| b == 0x99),
                            "seed {seed} page {p} sector {sector} had mixed intra-sector bytes"
                        );
                    }
                }
            }
            if page_states.windows(2).any(|w| w[0] == 0 && w[1] == 1) {
                saw_reordered_blocks = true;
            }
            assert_eq!(
                report.torn_pages + report.dropped_dirty_pages + report.persisted_dirty_pages,
                4
            );
            // The interpreter is slow: one example of each outcome is enough there.
            if cfg!(miri)
                && saw_full_drop
                && saw_full_persist
                && saw_torn_512b
                && saw_reordered_blocks
            {
                break;
            }
        }

        assert!(saw_full_drop, "expected dropped dirty 4KB block");
        assert!(saw_full_persist, "expected persisted dirty 4KB block");
        assert!(saw_torn_512b, "expected 512B sub-sector torn block");
        assert!(
            saw_reordered_blocks,
            "expected out-of-order block persistence"
        );
    });
}

fn lazy_wal_record(seq: u64, term: u64, id: &str, payload: Vec<u8>) -> WalRecord {
    WalRecord::index(
        SeqNo::new(seq).expect("seq"),
        PrimaryTerm::new(term),
        1,
        None,
        id,
        payload,
    )
}

#[test]
fn lazy_wal_open_creates_no_file_and_stops_cleanly() {
    run_current_thread(async {
        let io = Arc::new(SimStorageIo::new());
        let buf_pool = AlignedBufPool::with_capacity(4);
        let wal_dir = PathBuf::from("/lazy_empty/wal");
        let shard_dir = PathBuf::from("/lazy_empty");
        io.create_dir_all(&wal_dir).expect("mkdir");
        let shard = [0xA1; 16];
        let seg_size = (WAL_BLOCK_SIZE * 2) as u64;

        let pool = Arc::new(
            WalSegmentPool::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir.clone(),
                WalSegmentPoolConfig::default().with_segment_size(seg_size),
            )
            .expect("pool"),
        );
        let cfg = GroupCommitConfig::new(shard)
            .with_initial_wal_gen(5)
            .with_segment_size(seg_size)
            .with_max_frame_bytes(WAL_BLOCK_SIZE);

        let writer = WalWriter::open(Arc::clone(&pool), cfg)
            .await
            .expect("open writer");
        assert!(io.read_dir(&wal_dir).await.expect("read_dir").is_empty());
        assert_eq!(pool.stats().allocated_fresh, 0);
        assert_eq!(pool.stats().reused_recycled, 0);
        assert!(!writer.active_segment_reused());
        writer.sync_active().await.expect("sync empty");
        assert_eq!(
            writer.retire_before(5).await.expect("retire at active"),
            RetireStats::default()
        );
        assert!(matches!(
            writer.retire_before(6).await,
            Err(QuorixError::IllegalArgument { .. })
        ));
        drop(writer);

        let gc_shutdown = GroupCommitWal::open(Arc::clone(&pool), cfg)
            .await
            .expect("open gc shutdown");
        gc_shutdown.shutdown().await.expect("shutdown empty");
        let gc_drop = GroupCommitWal::open(Arc::clone(&pool), cfg)
            .await
            .expect("open gc drop");
        drop(gc_drop);
        assert!(io.read_dir(&wal_dir).await.expect("read_dir").is_empty());

        // A recorded min_wal_gen whose file never came into being replays cleanly as empty.
        let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
        let commit_mgr = ShardCommitManager::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            shard_dir.clone(),
            shard,
            None,
        );
        let meta = CommitMeta::new(
            1,
            shard,
            PrimaryTerm::INITIAL,
            SeqNo::NO_OPS_PERFORMED,
            SeqNo::NO_OPS_PERFORMED,
            5,
            Vec::new(),
        );
        commit_mgr
            .commit_next(&meta, &[], None, &NoPinnedSegments)
            .await
            .expect("commit");
        let recovered = recover_shard(
            io.as_ref(),
            &buf_pool,
            &shard_dir,
            &wal_dir,
            shard,
            &verifier,
            WalReplayOptions::default(),
        )
        .await
        .expect("recover empty");
        assert!(recovered.wal_replay.is_clean());
        assert!(recovered.wal_replay.entries.is_empty());
        assert!(recovered.wal_replay.segments.is_empty());
    });
}

#[test]
fn lazy_wal_failed_first_create_leaves_writer_usable_and_survives_power_loss() {
    let cases = [
        (
            "prealloc_enospc",
            SimFaultRule::one_shot(SimFaultOp::PreallocateZeroed, SimFaultKind::NoSpace),
        ),
        (
            "rename_eio",
            SimFaultRule::one_shot(SimFaultOp::AtomicRename, SimFaultKind::Io),
        ),
        (
            "fsync_dir_eio",
            SimFaultRule::one_shot(SimFaultOp::FsyncDir, SimFaultKind::Io),
        ),
        (
            "first_write_eio",
            SimFaultRule::one_shot(SimFaultOp::WriteAt, SimFaultKind::Io),
        ),
    ];

    for (idx, (label, rule)) in cases.into_iter().enumerate() {
        // Sub-check A: retry on the same live WalWriter instance succeeds durably.
        let rule_a = rule.clone();
        run_current_thread(async move {
            let io = Arc::new(SimStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let wal_dir = PathBuf::from(format!("/lazy_fail_{label}_retry/wal"));
            io.create_dir_all(&wal_dir).expect("mkdir");
            let shard = [0xB0u8.wrapping_add(idx as u8); 16];
            let seg_size = (WAL_BLOCK_SIZE * 2) as u64;

            let pool = Arc::new(
                WalSegmentPool::new(
                    Arc::clone(&io),
                    Arc::clone(&buf_pool),
                    wal_dir.clone(),
                    WalSegmentPoolConfig::default().with_segment_size(seg_size),
                )
                .expect("pool"),
            );
            let cfg = GroupCommitConfig::new(shard)
                .with_segment_size(seg_size)
                .with_max_frame_bytes(WAL_BLOCK_SIZE);
            let mut writer = WalWriter::open(Arc::clone(&pool), cfg).await.expect("open");

            let r1 = lazy_wal_record(0, 1, "r1", b"first".to_vec());
            io.inject_fault(rule_a);
            assert!(
                writer
                    .append_records(1, std::slice::from_ref(&r1))
                    .await
                    .is_err(),
                "{label}: injected fault must fail the first write"
            );
            assert_eq!(writer.last_committed_lsn(), None);
            assert_eq!(writer.current_offset(), 0);
            assert_eq!(writer.segment_rotations(), 0);

            let r2 = lazy_wal_record(1, 1, "r2", b"retry".to_vec());
            let receipt = writer
                .append_records(1, std::slice::from_ref(&r2))
                .await
                .expect("retry on same writer succeeds");
            assert_eq!(receipt.start_wal_gen, 1);
            assert_eq!(writer.segment_rotations(), 0);

            let _ = io.simulate_power_loss(200 + idx as u64);
            let after_retry = replay_wal_dir(
                io.as_ref(),
                &buf_pool,
                &wal_dir,
                shard,
                1,
                WalReplayOptions::default(),
            )
            .await
            .expect("replay after retry");
            assert!(after_retry.is_clean(), "{label}: replay must be clean");
            assert_eq!(after_retry.into_records(), vec![r2]);
        });

        // Sub-check B: power loss immediately after the failed write never exposes it.
        run_current_thread(async move {
            let io = Arc::new(SimStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let wal_dir = PathBuf::from(format!("/lazy_fail_{label}_crash/wal"));
            io.create_dir_all(&wal_dir).expect("mkdir");
            let shard = [0xC0u8.wrapping_add(idx as u8); 16];
            let seg_size = (WAL_BLOCK_SIZE * 2) as u64;

            let pool = Arc::new(
                WalSegmentPool::new(
                    Arc::clone(&io),
                    Arc::clone(&buf_pool),
                    wal_dir.clone(),
                    WalSegmentPoolConfig::default().with_segment_size(seg_size),
                )
                .expect("pool"),
            );
            let cfg = GroupCommitConfig::new(shard)
                .with_segment_size(seg_size)
                .with_max_frame_bytes(WAL_BLOCK_SIZE);
            let mut writer = WalWriter::open(Arc::clone(&pool), cfg).await.expect("open");

            let r1 = lazy_wal_record(0, 1, "r1", b"first".to_vec());
            io.inject_fault(rule);
            assert!(
                writer
                    .append_records(1, std::slice::from_ref(&r1))
                    .await
                    .is_err(),
                "{label}: injected fault must fail the first write"
            );
            drop(writer);
            let _ = io.simulate_power_loss(100 + idx as u64);
            let crashed_replay = replay_wal_dir(
                io.as_ref(),
                &buf_pool,
                &wal_dir,
                shard,
                1,
                WalReplayOptions::default(),
            )
            .await
            .expect("replay after failed first write");
            assert!(
                crashed_replay.entries.is_empty(),
                "{label}: failed write must not be recovered"
            );
            pool.cleanup_orphan_temps().await.expect("cleanup");
            let entries = io.read_dir(&wal_dir).await.expect("read_dir");
            assert!(
                !entries.iter().any(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(is_wal_alloc_temp_filename)
                }),
                "{label}: no orphan temp files after cleanup"
            );
        });
    }
}

#[test]
fn lazy_wal_retire_before_without_active_file_preserves_recycled_and_replays_cleanly() {
    run_current_thread(async {
        let io = Arc::new(SimStorageIo::new());
        let buf_pool = AlignedBufPool::with_capacity(4);
        let wal_dir = PathBuf::from("/lazy_retire/wal");
        io.create_dir_all(&wal_dir).expect("mkdir");
        let shard = [0xC4; 16];
        let seg_size = WAL_BLOCK_SIZE as u64;

        let pool = Arc::new(
            WalSegmentPool::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir.clone(),
                WalSegmentPoolConfig::default()
                    .with_segment_size(seg_size)
                    .with_max_recycled_segments(2),
            )
            .expect("pool"),
        );
        let cfg = GroupCommitConfig::new(shard)
            .with_segment_size(seg_size)
            .with_max_frame_bytes(WAL_BLOCK_SIZE);
        let mut writer = WalWriter::open(Arc::clone(&pool), cfg).await.expect("open");

        let r1 = lazy_wal_record(0, 1, "g1", b"one".to_vec());
        let r2 = lazy_wal_record(1, 1, "g2", b"two".to_vec());
        writer
            .append_records(1, std::slice::from_ref(&r1))
            .await
            .expect("g1");
        writer
            .append_records(1, std::slice::from_ref(&r2))
            .await
            .expect("g2");
        assert_eq!(writer.current_wal_gen(), 2);

        // Retire gen 1 into the recycle pool; gen 2 stays active.
        assert_eq!(
            writer.retire_before(2).await.expect("retire g1").recycled,
            1
        );
        assert_eq!(
            pool.list_active_segments()
                .await
                .expect("active")
                .iter()
                .map(|(g, _)| *g)
                .collect::<Vec<_>>(),
            vec![2]
        );
        drop(writer);
        let _ = io.simulate_power_loss(301);

        // Reopen lazily at gen 3 with no file created for gen 3.
        let pool2 = Arc::new(
            WalSegmentPool::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir.clone(),
                WalSegmentPoolConfig::default()
                    .with_segment_size(seg_size)
                    .with_max_recycled_segments(2),
            )
            .expect("pool2"),
        );
        pool2.cleanup_orphan_temps().await.expect("reload recycled");
        let mut writer2 = WalWriter::open(
            Arc::clone(&pool2),
            cfg.with_initial_wal_gen(3).with_initial_lsn(1),
        )
        .await
        .expect("reopen lazy");
        assert_eq!(pool2.stats().recycled_available, 1);

        // Retire gen 2 while gen 3 still has no file; both recycled slots hold retired files.
        let retired = writer2.retire_before(3).await.expect("retire g2");
        assert_eq!(retired.recycled, 1);
        assert!(
            pool2
                .list_active_segments()
                .await
                .expect("no active")
                .is_empty()
        );
        assert_eq!(pool2.stats().recycled_available, 2);

        let empty_replay = replay_wal_dir(
            io.as_ref(),
            &buf_pool,
            &wal_dir,
            shard,
            3,
            WalReplayOptions::default(),
        )
        .await
        .expect("replay empty");
        assert!(empty_replay.is_clean());
        assert!(empty_replay.entries.is_empty());

        // First write in gen 3 reuses a recycled file and survives power loss.
        let r3 = lazy_wal_record(2, 1, "g3", b"three".to_vec());
        let receipt = writer2
            .append_records(1, std::slice::from_ref(&r3))
            .await
            .expect("append g3");
        assert_eq!(receipt.start_wal_gen, 3);
        assert!(writer2.active_segment_reused());

        let _ = io.simulate_power_loss(302);
        let final_replay = replay_wal_dir(
            io.as_ref(),
            &buf_pool,
            &wal_dir,
            shard,
            3,
            WalReplayOptions::default(),
        )
        .await
        .expect("final replay");
        assert!(final_replay.is_clean());
        assert_eq!(final_replay.into_records(), vec![r3]);
    });
}

/// Deterministic `SimStorageIo` test for #226: writes multi-frame continuation chains across 2
/// and 3 small WAL segments, commits/retires safely without splitting any chain, and verifies
/// crash recovery plus legacy 1.2.1 `CONT_MID`/`CONT_END` recovery via `recover_shard`.
#[test]
fn sim_wal_continuation_chains_across_two_and_three_files_and_legacy_orphan_recovery() {
    run_current_thread(async {
        let io = Arc::new(SimStorageIo::new());
        let buf_pool = AlignedBufPool::with_capacity(4);
        let shard = [0xC6; 16];
        let shard_dir = PathBuf::from("/sim/wal-chain");
        let wal_dir = shard_dir.join("wal");
        io.create_dir_all(&wal_dir).expect("mkdir wal");

        // 16 KiB segment with 4 KiB frame cap forces multi-frame continuation chains across 3 files.
        let pool = Arc::new(
            WalSegmentPool::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir.clone(),
                WalSegmentPoolConfig::default()
                    .with_segment_size(16 * 1024)
                    .with_max_recycled_segments(2),
            )
            .expect("pool"),
        );
        let cfg = GroupCommitConfig::new(shard)
            .with_initial_wal_gen(1)
            .with_initial_lsn(1)
            .with_segment_size(16 * 1024)
            .with_max_frame_bytes(WAL_BLOCK_SIZE);
        let mut writer = WalWriter::open(pool, cfg).await.expect("open writer");

        // Record spanning 3 files (~36 KiB payload with 4 KiB frame cap and 16 KiB segments).
        let big = lazy_wal_record(0, 1, "big-3file", vec![b'x'; 36 * 1024]);
        let receipt_big = writer
            .append_records(1, std::slice::from_ref(&big))
            .await
            .expect("append big");
        assert!(
            receipt_big.end_wal_gen >= receipt_big.start_wal_gen + 2,
            "expected chain spanning >= 3 files, got {}..={}",
            receipt_big.start_wal_gen,
            receipt_big.end_wal_gen
        );
        let after = lazy_wal_record(1, 1, "after", b"small".to_vec());
        writer
            .append_records(1, std::slice::from_ref(&after))
            .await
            .expect("append after");

        // Simulate power loss and recover from start_wal_gen: both records must survive intact.
        let _ = io.simulate_power_loss(2261);
        let replay = replay_wal_dir(
            io.as_ref(),
            &buf_pool,
            &wal_dir,
            shard,
            receipt_big.start_wal_gen,
            WalReplayOptions::default(),
        )
        .await
        .expect("replay 3-file chain");
        assert!(replay.is_clean(), "expected clean replay: {replay:?}");
        assert_eq!(replay.into_records(), vec![big, after]);
    });
}

/// Builds a 1.2.1-layout directory with `min_wal_gen = 50`, where `wal_0000000000000032.qwal`
/// starts at offset 0 with an orphan `CONT_MID`/`CONT_END` chain left behind by retiring gen 49,
/// followed by valid confirmed records, and verifies `recover_shard` skips the orphan chain and
/// replays every record after it. Also tests that corrupting a middle frame is refused rather
/// than silently truncated.
#[test]
fn sim_legacy_121_orphan_chain_recovers_via_recover_shard_and_corrupt_mid_refused() {
    use quorix_storage::{
        FLAG_CONT_END, FLAG_CONT_MID, FLAG_NONE, WalFrameContext, WalFrameMeta, encode_frame_to_vec,
    };

    run_current_thread(async {
        let io = Arc::new(SimStorageIo::new());
        let buf_pool = AlignedBufPool::with_capacity(4);
        let shard = [0xD1; 16];
        let shard_dir = PathBuf::from("/sim/legacy-121");
        let wal_dir = shard_dir.join("wal");
        io.create_dir_all(&wal_dir).expect("mkdir wal");

        // Commit at min_wal_gen = 50 covering seq <= 19263 (gen 49 already retired by 1.2.1).
        let meta = CommitMeta::new(
            59,
            shard,
            PrimaryTerm::new(12),
            SeqNo::new(19263).expect("seq"),
            SeqNo::new(19263).expect("seq"),
            50,
            Vec::new(),
        );
        let meta_bytes = encode_commit_meta(&meta).expect("encode commit");
        write_bytes(
            &io,
            &buf_pool,
            &shard_dir.join(commit_meta_filename(59)),
            &meta_bytes,
            SyncMode::Dsync,
        )
        .await
        .expect("write commit");
        io.fsync_dir(&shard_dir).await.expect("fsync shard_dir");

        // Construct gen 50 starting with CONT_MID (263), CONT_END (264), then seq 19264 (265).
        let mid = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 50,
                frame_offset: 0,
            },
            WalFrameMeta {
                flags: FLAG_CONT_MID,
                record_count: 0,
                lsn: 263,
                term: 12,
            },
            &[0xAA; 128],
        )
        .expect("mid");
        let end = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 50,
                frame_offset: mid.len() as u64,
            },
            WalFrameMeta {
                flags: FLAG_CONT_END,
                record_count: 0,
                lsn: 264,
                term: 12,
            },
            &[0xBB; 64],
        )
        .expect("end");
        let rec = WalRecord::index(
            SeqNo::new(19264).expect("seq"),
            PrimaryTerm::new(12),
            1,
            None,
            "656",
            br#"{"v":1}"#.to_vec(),
        );
        let payload = encode_records(std::slice::from_ref(&rec)).expect("encode rec");
        let after = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 50,
                frame_offset: (mid.len() + end.len()) as u64,
            },
            WalFrameMeta {
                flags: FLAG_NONE,
                record_count: 1,
                lsn: 265,
                term: 12,
            },
            &payload,
        )
        .expect("after");

        let mut seg50 = Vec::with_capacity(mid.len() + end.len() + after.len());
        seg50.extend_from_slice(&mid);
        seg50.extend_from_slice(&end);
        seg50.extend_from_slice(&after);
        let seg50_path = wal_dir.join("wal_0000000000000032.qwal");
        write_bytes(&io, &buf_pool, &seg50_path, &seg50, SyncMode::Dsync)
            .await
            .expect("write seg50");
        io.fsync_dir(&wal_dir).await.expect("fsync wal_dir");

        let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
        let recovered = recover_shard(
            io.as_ref(),
            &buf_pool,
            &shard_dir,
            &wal_dir,
            shard,
            &verifier,
            WalReplayOptions::default(),
        )
        .await
        .expect("recover legacy 1.2.1");
        assert!(
            recovered.wal_replay.is_clean(),
            "{:?}",
            recovered.wal_replay
        );
        assert_eq!(recovered.wal_replay.skipped_leading_orphan_frames, 2);
        assert_eq!(
            recovered.wal_replay.skipped_leading_orphan_lsn_range,
            Some((263, 264))
        );
        assert_eq!(recovered.wal_replay.into_records(), vec![rec]);

        // Corrupt a byte inside the CONT_END middle frame: recover_shard must flag interior corruption.
        let mut bad_seg50 = seg50;
        bad_seg50[mid.len() + 48] ^= 0xFF;
        write_bytes(&io, &buf_pool, &seg50_path, &bad_seg50, SyncMode::Dsync)
            .await
            .expect("write bad seg50");
        let bad = recover_shard(
            io.as_ref(),
            &buf_pool,
            &shard_dir,
            &wal_dir,
            shard,
            &verifier,
            WalReplayOptions::default(),
        )
        .await
        .expect("recover returns truncation metadata");
        let trunc = bad.wal_replay.truncation.expect("must refuse corrupt mid");
        assert!(
            trunc.is_interior_corruption,
            "expected interior corruption: {trunc:?}"
        );
        assert_eq!(trunc.next_valid_lsn, Some(265));
    });
}

/// Deterministic crash loop around rotation + commit + retire with small 16 KiB WAL segments:
/// forces frequent 2-file and 3-file continuation chains and verifies that crashing at every
/// write/sync/rename step preserves every confirmed write without duplicating unconfirmed ones.
#[test]
fn sim_wal_chain_rotation_commit_retire_crashes_at_every_step() {
    run_current_thread(async {
        let seg_size: u64 = 16 * 1024;
        let shard = [0xE2; 16];
        let mut saw_two_file = false;
        let mut saw_three_file = false;
        let mut saw_two_file_retire = false;
        let mut saw_three_file_retire = false;
        let mut saw_retire = false;

        for step in 0..8u64 {
            let io = Arc::new(SimStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let shard_dir = PathBuf::from(format!("/sim/chain-step-{step}"));
            let wal_dir = shard_dir.join("wal");
            io.create_dir_all(&wal_dir).expect("mkdir wal");

            let pool = Arc::new(
                WalSegmentPool::new(
                    Arc::clone(&io),
                    Arc::clone(&buf_pool),
                    wal_dir.clone(),
                    WalSegmentPoolConfig::default()
                        .with_segment_size(seg_size)
                        .with_max_recycled_segments(2),
                )
                .expect("pool"),
            );
            let cfg = GroupCommitConfig::new(shard)
                .with_initial_wal_gen(1)
                .with_initial_lsn(1)
                .with_segment_size(seg_size)
                .with_max_frame_bytes(WAL_BLOCK_SIZE);
            let mut writer = WalWriter::open(Arc::clone(&pool), cfg)
                .await
                .expect("open writer");

            // Alternate 2-file (~20 KiB) and 3-file (~36 KiB) continuation records so both
            // chain widths reach commit + retire (`step == 3` -> 3-file, `step == 7` -> 2-file).
            let is_three_file = matches!(step, 1 | 3 | 5);
            let payload_len = if is_three_file { 36 * 1024 } else { 20 * 1024 };
            let first = lazy_wal_record(0, 1, "first", vec![b'a'; payload_len]);
            let r1 = writer
                .append_records(1, std::slice::from_ref(&first))
                .await
                .expect("append first");
            if r1.end_wal_gen == r1.start_wal_gen + 1 {
                saw_two_file = true;
            }
            if r1.end_wal_gen >= r1.start_wal_gen + 2 {
                saw_three_file = true;
            }
            let second = lazy_wal_record(1, 1, "second", b"after-chain".to_vec());
            let r2 = writer
                .append_records(1, std::slice::from_ref(&second))
                .await
                .expect("append second");

            // Compute safe min_wal_gen using the same rule as ShardDiskHandle::wal_floor_gen:
            // keep the chain's start_wal_gen while any later file in the chain is retained.
            let req_floor = r2.end_wal_gen;
            let safe_floor = if r1.start_wal_gen < req_floor && r1.end_wal_gen >= req_floor {
                r1.start_wal_gen
            } else {
                req_floor
            };

            let mut commit_min_gen = safe_floor;
            let mut commit_max_seq = 0u64;
            let mut expected = vec![first, second];
            let mut retired_before: Option<u64> = None;
            if step % 4 == 3 && safe_floor == 1 {
                // Append filler until a new record starts strictly after `r2.end_wal_gen`, then
                // commit through the filler and retire past the continuation chain cleanly.
                let mut next_seq = 2u64;
                let mut last_gen = r2.end_wal_gen;
                let mut last_rec = None;
                let mut last_receipt = None;
                while last_gen <= r2.end_wal_gen {
                    let rec = lazy_wal_record(next_seq, 1, "fill", vec![b'z'; 16 * 1024]);
                    let receipt = writer
                        .append_records(1, std::slice::from_ref(&rec))
                        .await
                        .expect("append filler");
                    last_gen = receipt.start_wal_gen;
                    expected.push(rec.clone());
                    last_rec = Some(rec);
                    last_receipt = Some(receipt);
                    next_seq += 1;
                }
                let final_receipt = last_receipt.expect("filler receipt");
                let final_rec = last_rec.expect("filler rec");
                commit_min_gen = final_receipt.start_wal_gen;
                commit_max_seq = (final_rec.seq_no.as_i64() - 1) as u64;
                retired_before = Some(commit_min_gen);
                expected = vec![final_rec];
            }

            // Stage commit at varying durability steps before power loss.
            let meta = CommitMeta::new(
                1,
                shard,
                PrimaryTerm::new(1),
                SeqNo::new(commit_max_seq).expect("seq"),
                SeqNo::new(commit_max_seq).expect("seq"),
                commit_min_gen,
                Vec::new(),
            );
            let encoded = encode_commit_meta(&meta).expect("encode");
            let tmp_path = shard_dir.join(commit_meta_temp_filename(1));
            let final_path = shard_dir.join(commit_meta_filename(1));
            match step % 4 {
                0 => {
                    write_bytes(&io, &buf_pool, &tmp_path, &encoded, SyncMode::None)
                        .await
                        .expect("tmp none");
                }
                1 => {
                    write_bytes(&io, &buf_pool, &tmp_path, &encoded, SyncMode::Dsync)
                        .await
                        .expect("tmp dsync");
                    io.fsync_dir(&shard_dir).await.expect("fsync tmp dir");
                }
                2 => {
                    write_bytes(&io, &buf_pool, &tmp_path, &encoded, SyncMode::Dsync)
                        .await
                        .expect("tmp dsync");
                    io.atomic_rename(&tmp_path, &final_path)
                        .await
                        .expect("rename");
                }
                _ => {
                    write_bytes(&io, &buf_pool, &tmp_path, &encoded, SyncMode::Dsync)
                        .await
                        .expect("tmp dsync");
                    io.atomic_rename(&tmp_path, &final_path)
                        .await
                        .expect("rename");
                    io.fsync_dir(&shard_dir).await.expect("fsync final dir");
                    if let Some(floor) = retired_before
                        && floor > 1
                    {
                        let retired = writer.retire_before(floor).await.expect("retire");
                        if retired.recycled + retired.deleted > 0 {
                            saw_retire = true;
                            if is_three_file {
                                saw_three_file_retire = true;
                            } else {
                                saw_two_file_retire = true;
                            }
                        }
                    }
                }
            }

            let _ = io.simulate_power_loss(2270 + step);
            let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
            let recovered = recover_shard(
                io.as_ref(),
                &buf_pool,
                &shard_dir,
                &wal_dir,
                shard,
                &verifier,
                WalReplayOptions::default(),
            )
            .await
            .expect("recover after crash");
            assert!(
                recovered.wal_replay.is_clean_or_recycled_eof(),
                "step {step} unexpected truncation: {:?}",
                recovered.wal_replay
            );
            let recs = recovered.wal_replay.into_records();
            assert_eq!(recs, expected, "step {step} records mismatch");
        }
        assert!(saw_two_file, "expected 2-file continuation chain");
        assert!(saw_three_file, "expected 3-file continuation chain");
        assert!(saw_two_file_retire, "expected retire after 2-file chain");
        assert!(saw_three_file_retire, "expected retire after 3-file chain");
        assert!(saw_retire, "expected retire_before to retire >= 1 file");
    });
}

/// The last block of a WAL file can be incomplete. Linux refuses direct reads that are not whole blocks, so the bytes at
/// the end have to be read as a block and cut afterwards.
#[test]
fn wal_file_with_an_incomplete_last_block_opens_up_to_its_last_record() {
    run_current_thread(async {
        for extra in [1usize, 16, WAL_BLOCK_SIZE - 1, WAL_BLOCK_SIZE + 5] {
            let io = Arc::new(SimStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let wal_dir = PathBuf::from("/uneven/wal");
            io.create_dir_all(&wal_dir).expect("mkdir");
            let shard = [0xC7; 16];
            let pool = Arc::new(
                WalSegmentPool::new(
                    Arc::clone(&io),
                    Arc::clone(&buf_pool),
                    wal_dir.clone(),
                    WalSegmentPoolConfig::default().with_segment_size(WAL_BLOCK_SIZE as u64),
                )
                .expect("pool"),
            );
            let cfg = GroupCommitConfig::new(shard)
                .with_segment_size(WAL_BLOCK_SIZE as u64)
                .with_max_frame_bytes(WAL_BLOCK_SIZE);
            let mut writer = WalWriter::open(pool, cfg).await.expect("open");
            let rec = lazy_wal_record(0, 1, "kept", b"one".to_vec());
            writer
                .append_records(1, std::slice::from_ref(&rec))
                .await
                .expect("append");
            drop(writer);

            let path = wal_dir.join(quorix_storage::wal_segment_filename(1));
            let file = io
                .open_buffered(&path, OpenFlags::direct_wal_rw())
                .await
                .expect("open wal");
            let mut garbage = buf_pool.acquire(extra);
            garbage.extend_from_slice(&vec![0xA5; extra]);
            let (res, _) = file
                .write_at(WAL_BLOCK_SIZE as u64, garbage, SyncMode::Dsync)
                .await;
            assert_eq!(res.expect("garbage"), extra);

            let replay = replay_wal_dir(
                io.as_ref(),
                &buf_pool,
                &wal_dir,
                shard,
                1,
                WalReplayOptions::default(),
            )
            .await
            .unwrap_or_else(|err| panic!("{extra} bytes behind the last frame: {err}"));
            assert!(
                !replay.torn_tails.is_empty(),
                "{extra} bytes are a torn tail"
            );
            assert_eq!(replay.into_records(), vec![rec]);
        }
    });
}

/// An append that moved on to the next file and failed there leaves the writer where it was, and
/// the retry moves on again.
#[test]
fn sim_a_failed_append_into_the_next_file_is_retried_there() {
    run_current_thread(async {
        let io = Arc::new(SimStorageIo::new());
        let buf_pool = AlignedBufPool::with_capacity(4);
        let shard = [0xF4; 16];
        let wal_dir = PathBuf::from("/sim/retry-rotated/wal");
        io.create_dir_all(&wal_dir).expect("mkdir wal");
        let pool = Arc::new(
            WalSegmentPool::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir.clone(),
                WalSegmentPoolConfig::default().with_segment_size(16 * 1024),
            )
            .expect("pool"),
        );
        let cfg = GroupCommitConfig::new(shard)
            .with_initial_wal_gen(1)
            .with_initial_lsn(1)
            .with_segment_size(16 * 1024)
            .with_max_frame_bytes(WAL_BLOCK_SIZE);
        let mut writer = WalWriter::open(pool, cfg).await.expect("open writer");
        let lead = lazy_wal_record(0, 1, "lead", vec![b'a'; 64]);
        writer
            .append_records(1, std::slice::from_ref(&lead))
            .await
            .expect("lead");
        let before = writer.cursor();

        io.inject_fault(SimFaultRule::one_shot(
            SimFaultOp::WriteAt,
            SimFaultKind::NoSpace,
        ));
        let big = lazy_wal_record(1, 1, "big", vec![b'b'; 14 * 1024]);
        writer
            .append_records(1, std::slice::from_ref(&big))
            .await
            .expect_err("the disk is full");
        assert_eq!(writer.cursor(), before);
        assert_eq!(writer.current_wal_gen(), 1);

        let receipt = writer
            .append_records(1, std::slice::from_ref(&big))
            .await
            .expect("retry");
        assert_eq!((receipt.start_wal_gen, receipt.start_frame_offset), (2, 0));
        let _ = io.simulate_power_loss(7);
        let replay = replay_wal_dir(
            io.as_ref(),
            &buf_pool,
            &wal_dir,
            shard,
            1,
            WalReplayOptions::default(),
        )
        .await
        .expect("replay");
        assert!(replay.is_clean(), "{:?}", replay.truncation);
        assert_eq!(replay.into_records(), vec![lead, big]);
    });
}
