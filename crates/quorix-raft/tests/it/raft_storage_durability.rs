//! Durability, crash-recovery, corruption-detection, and OpenRaft compliance tests for
//! [`QuorixRaftLogStorage`] and [`QuorixRaftStateMachine`].

use std::collections::BTreeMap;
use std::io::{self, Cursor};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use openraft::storage::{
    IOFlushed, RaftLogReader, RaftLogStorage, RaftSnapshotBuilder, RaftStateMachine,
};
use openraft::testing::log::{StoreBuilder, Suite};
use openraft::type_config::TypeConfigExt;
use openraft::type_config::alias::{EntryOf, LeaderIdOf, LogIdOf, VoteOf};
use openraft::vote::RaftLeaderId;
use openraft::{EntryPayload, ErrorSubject, ErrorVerb, StorageError};
use quorix_raft::{
    COMMITTED_FILENAME, LOG_FILENAME, PURGED_FILENAME, QuorixRaftLogStorage,
    QuorixRaftStateMachine, QuorixRaftTypeConfig, RaftCommand, SNAPSHOT_FILENAME, VOTE_FILENAME,
    inspect_log_file,
};
use quorix_storage::{
    AlignedBuf, OpenFlags, PAGE_SIZE, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
};

type QEntry = EntryOf<QuorixRaftTypeConfig>;
type QLeaderId = LeaderIdOf<QuorixRaftTypeConfig>;
type QLogId = LogIdOf<QuorixRaftTypeConfig>;
type QVote = VoteOf<QuorixRaftTypeConfig>;

struct QuorixSimStoreBuilder;

impl
    StoreBuilder<
        QuorixRaftTypeConfig,
        QuorixRaftLogStorage<SimStorageIo>,
        QuorixRaftStateMachine<SimStorageIo>,
        (),
    > for QuorixSimStoreBuilder
{
    async fn build(
        &self,
    ) -> Result<
        (
            (),
            QuorixRaftLogStorage<SimStorageIo>,
            QuorixRaftStateMachine<SimStorageIo>,
        ),
        StorageError<QuorixRaftTypeConfig>,
    > {
        let storage = Arc::new(SimStorageIo::new());
        let dir = PathBuf::from("/raft");
        storage.create_dir_all(&dir).map_err(|e| {
            StorageError::from_io_error(
                ErrorSubject::Logs,
                ErrorVerb::Read,
                io::Error::other(e.to_string()),
            )
        })?;
        let log_store = QuorixRaftLogStorage::open(Arc::clone(&storage), dir.clone())
            .await
            .map_err(|e| StorageError::from_io_error(ErrorSubject::Logs, ErrorVerb::Read, e))?;
        let sm = QuorixRaftStateMachine::open(storage, dir)
            .await
            .map_err(|e| {
                StorageError::from_io_error(ErrorSubject::StateMachine, ErrorVerb::Read, e)
            })?;
        Ok(((), log_store, sm))
    }
}

fn make_log_id(term: u64, node_id: u64, index: u64) -> QLogId {
    QLogId::new(QLeaderId::new(term, node_id).to_committed(), index)
}

fn make_put_entry(term: u64, node_id: u64, index: u64, key: &str, val: Vec<u8>) -> QEntry {
    QEntry {
        log_id: make_log_id(term, node_id, index),
        payload: EntryPayload::Normal(RaftCommand::Put {
            key: key.to_owned(),
            value: val,
        }),
    }
}

async fn append_acked(
    log_store: &mut QuorixRaftLogStorage<SimStorageIo>,
    entries: Vec<QEntry>,
) -> io::Result<()> {
    let (tx, rx) = QuorixRaftTypeConfig::oneshot();
    log_store.append(entries, IOFlushed::signal(tx)).await?;
    rx.await
        .map_err(|_| io::Error::other("IOFlushed channel dropped"))?
}

async fn write_raw_file(storage: &SimStorageIo, path: &Path, bytes: &[u8]) {
    let file = storage
        .open_buffered(path, OpenFlags::create_truncate())
        .await
        .expect("open_buffered");
    let mut offset = 0u64;
    for chunk in bytes.chunks(PAGE_SIZE * 8) {
        let mut buf = AlignedBuf::new_unpooled(chunk.len().next_multiple_of(PAGE_SIZE));
        buf.write_from_slice(chunk).expect("write_from_slice");
        let (res, _buf) = file.write_at(offset, buf, SyncMode::None).await;
        res.expect("write_at");
        offset += chunk.len() as u64;
    }
    file.fsync().await.expect("fsync");
    storage
        .fsync_dir(path.parent().expect("parent"))
        .await
        .expect("fsync_dir");
}

async fn append_unflushed_tail(storage: &SimStorageIo, path: &Path, junk: &[u8]) {
    let file = storage
        .open_buffered(path, OpenFlags::read_write_create())
        .await
        .expect("open_buffered");
    let end = file.len().await.expect("len");
    let mut buf = AlignedBuf::new_unpooled(junk.len().next_multiple_of(PAGE_SIZE));
    buf.write_from_slice(junk).expect("write_from_slice");
    let (res, _buf) = file.write_at(end, buf, SyncMode::None).await;
    res.expect("write_at");
}

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn vote_key(v: &QVote) -> (u64, u64, bool) {
    (v.leader_id.term, v.leader_id.node_id, v.committed)
}

#[tokio::test]
async fn openraft_official_storage_compliance_suite() {
    Suite::test_all(QuorixSimStoreBuilder)
        .await
        .expect("OpenRaft Suite::test_all must pass 100%");
}

#[tokio::test]
async fn power_loss_crash_recovery_500_seeds() {
    let dir = PathBuf::from("/raft");

    for seed in 0u64..500 {
        let mut rng = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let storage = Arc::new(SimStorageIo::new());
        storage.create_dir_all(&dir).expect("create_dir_all");

        let mut log_store = QuorixRaftLogStorage::open(Arc::clone(&storage), dir.clone())
            .await
            .expect("initial log open");
        let mut sm = QuorixRaftStateMachine::open(Arc::clone(&storage), dir.clone())
            .await
            .expect("initial sm open");

        let mut expected_vote: Option<QVote> = None;
        let mut expected_committed: Option<QLogId> = None;
        let mut expected_purged: Option<QLogId> = None;
        let mut expected_entries: BTreeMap<u64, QEntry> = BTreeMap::new();
        let mut next_index = 1u64;
        let mut current_term = 1u64;
        let mut last_snapshot_log_id: Option<QLogId> = None;

        let ops = 6 + (next_u64(&mut rng) % 12);
        for step in 0..ops {
            let op = next_u64(&mut rng) % 6;
            match op {
                0 => {
                    // Save a strictly monotonic vote.
                    if next_u64(&mut rng).is_multiple_of(2) {
                        current_term += 1;
                    }
                    let node_id = 1 + (next_u64(&mut rng) % 5);
                    let committed = next_u64(&mut rng).is_multiple_of(2);
                    let candidate = if committed {
                        QVote::new_committed(current_term, node_id)
                    } else {
                        QVote::new(current_term, node_id)
                    };
                    if expected_vote.is_none_or(|prev| vote_key(&candidate) >= vote_key(&prev)) {
                        log_store.save_vote(&candidate).await.expect("save_vote");
                        expected_vote = Some(candidate);
                    }
                }
                1 | 2 => {
                    // Append 1..=3 entries and wait for IOFlushed ack.
                    let batch_len = 1 + (next_u64(&mut rng) % 3);
                    let mut batch = Vec::with_capacity(batch_len as usize);
                    for _ in 0..batch_len {
                        let key = format!("k-{seed}-{next_index}");
                        let val = format!("v-{seed}-{next_index}").into_bytes();
                        let entry = make_put_entry(current_term, 1, next_index, &key, val);
                        expected_entries.insert(next_index, entry.clone());
                        batch.push(entry);
                        next_index += 1;
                    }
                    append_acked(&mut log_store, batch)
                        .await
                        .expect("append acked");
                }
                3 => {
                    // Advance committed pointer to an existing acked entry.
                    if let Some((&_idx, last)) = expected_entries.last_key_value() {
                        let log_id = last.log_id;
                        log_store
                            .save_committed(Some(log_id))
                            .await
                            .expect("save_committed");
                        expected_committed = Some(log_id);
                    }
                }
                4 => {
                    // Truncate tail if there are entries strictly after committed/purged.
                    let floor = expected_committed
                        .map(|c| c.index)
                        .max(expected_purged.map(|p| p.index))
                        .unwrap_or(0);
                    if next_index > floor + 2 {
                        let keep_idx = floor + 1;
                        if let Some(keep_entry) = expected_entries.get(&keep_idx) {
                            let keep_id = keep_entry.log_id;
                            log_store
                                .truncate_after(Some(keep_id))
                                .await
                                .expect("truncate_after");
                            expected_entries.split_off(&(keep_idx + 1));
                            next_index = keep_idx + 1;
                        }
                    }
                }
                _ => {
                    // Build snapshot and optionally purge up to committed.
                    let mut builder = sm.get_snapshot_builder().await;
                    let snap = builder.build_snapshot().await.expect("build_snapshot");
                    sm.install_snapshot(&snap.meta, snap.snapshot)
                        .await
                        .expect("install_snapshot");
                    last_snapshot_log_id = snap.meta.last_log_id;

                    if let Some(committed) = expected_committed
                        && expected_purged.is_none_or(|p| committed.index > p.index)
                    {
                        log_store.purge(committed).await.expect("purge");
                        expected_purged = Some(committed);
                        let keep_from = committed.index + 1;
                        expected_entries = expected_entries.split_off(&keep_from);
                    }
                }
            }

            // Inject unflushed torn tail bytes before some power-loss events.
            let inject_torn = (step + seed).is_multiple_of(3);
            if inject_torn {
                let mut junk = vec![b'Q', b'L', b'O', b'G', 0xFF, 0x00, 0x00, 0x00];
                junk.extend_from_slice(&vec![0xAB; 24 + ((seed + step) as usize % 37)]);
                append_unflushed_tail(storage.as_ref(), &dir.join(LOG_FILENAME), &junk).await;
            }

            // Simulate power loss mid-workload periodically and verify invariants.
            if step == ops - 1 || next_u64(&mut rng).is_multiple_of(4) {
                let _report = storage.simulate_power_loss(seed.wrapping_mul(31).wrapping_add(step));

                log_store = QuorixRaftLogStorage::open(Arc::clone(&storage), dir.clone())
                    .await
                    .expect("log recover after power loss");
                sm = QuorixRaftStateMachine::open(Arc::clone(&storage), dir.clone())
                    .await
                    .expect("sm recover after power loss");

                let mut reader = log_store.get_log_reader().await;
                let recovered_vote = reader.read_vote().await.expect("read_vote");
                if let Some(exp_v) = expected_vote {
                    let rec_v = recovered_vote.expect("acked vote must survive power loss");
                    assert!(
                        vote_key(&rec_v) >= vote_key(&exp_v),
                        "seed {seed}: vote regressed from {exp_v:?} to {rec_v:?}"
                    );
                    assert_eq!(rec_v, exp_v, "seed {seed}: vote mismatch after recovery");
                }

                let recovered_committed = log_store.read_committed().await.expect("read_committed");
                assert_eq!(
                    recovered_committed, expected_committed,
                    "seed {seed}: committed pointer lost"
                );

                let state = log_store.get_log_state().await.expect("get_log_state");
                assert_eq!(
                    state.last_purged_log_id, expected_purged,
                    "seed {seed}: last_purged_log_id lost"
                );

                let recovered_entries = reader
                    .try_get_log_entries(..)
                    .await
                    .expect("read all recovered entries");
                let expected_vec: Vec<QEntry> = expected_entries.values().cloned().collect();
                assert_eq!(
                    recovered_entries, expected_vec,
                    "seed {seed}: acked log entries lost or corrupted across power loss"
                );

                let current_snap = sm
                    .get_current_snapshot()
                    .await
                    .expect("get_current_snapshot");
                if let Some(snap) = current_snap {
                    assert_eq!(snap.meta.last_log_id, last_snapshot_log_id);
                }
            }
        }
    }
}

#[tokio::test]
async fn checksum_corruption_detection_vote_committed_purged_snapshot_and_log() {
    let dir = PathBuf::from("/raft");
    let storage = Arc::new(SimStorageIo::new());
    storage.create_dir_all(&dir).expect("create_dir_all");

    let mut log_store = QuorixRaftLogStorage::open(Arc::clone(&storage), dir.clone())
        .await
        .expect("open log");
    let mut sm = QuorixRaftStateMachine::open(Arc::clone(&storage), dir.clone())
        .await
        .expect("open sm");

    log_store
        .save_vote(&QVote::new_committed(3, 2))
        .await
        .expect("save_vote");
    append_acked(
        &mut log_store,
        vec![
            make_put_entry(3, 2, 1, "a", b"1".to_vec()),
            make_put_entry(3, 2, 2, "b", b"2".to_vec()),
        ],
    )
    .await
    .expect("append");
    log_store
        .save_committed(Some(make_log_id(3, 2, 2)))
        .await
        .expect("save_committed");
    log_store.purge(make_log_id(3, 2, 1)).await.expect("purge");

    let mut builder = sm.get_snapshot_builder().await;
    let snap = builder.build_snapshot().await.expect("build_snapshot");
    let good_snap_bytes = snap.snapshot.into_inner();

    // 1. Corrupt vote.bin -> open must fail with InvalidData.
    let files = storage.snapshot_durable_files();
    let mut bad_vote = files[&dir.join(VOTE_FILENAME)].clone();
    let flip_idx = bad_vote.len() - 1;
    bad_vote[flip_idx] ^= 0xFF;
    write_raw_file(storage.as_ref(), &dir.join(VOTE_FILENAME), &bad_vote).await;
    let err = QuorixRaftLogStorage::open(Arc::clone(&storage), dir.clone())
        .await
        .err()
        .expect("corrupt vote must fail");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    // Restore vote.bin.
    write_raw_file(
        storage.as_ref(),
        &dir.join(VOTE_FILENAME),
        &files[&dir.join(VOTE_FILENAME)],
    )
    .await;

    // 2. Corrupt committed.bin -> open must fail with InvalidData.
    let mut bad_cmt = files[&dir.join(COMMITTED_FILENAME)].clone();
    let flip_idx = bad_cmt.len() - 1;
    bad_cmt[flip_idx] ^= 0x01;
    write_raw_file(storage.as_ref(), &dir.join(COMMITTED_FILENAME), &bad_cmt).await;
    let err = QuorixRaftLogStorage::open(Arc::clone(&storage), dir.clone())
        .await
        .err()
        .expect("corrupt committed must fail");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    write_raw_file(
        storage.as_ref(),
        &dir.join(COMMITTED_FILENAME),
        &files[&dir.join(COMMITTED_FILENAME)],
    )
    .await;

    // 3. Corrupt purged.bin -> open must fail with InvalidData.
    let mut bad_prg = files[&dir.join(PURGED_FILENAME)].clone();
    let flip_idx = bad_prg.len() - 1;
    bad_prg[flip_idx] ^= 0x40;
    write_raw_file(storage.as_ref(), &dir.join(PURGED_FILENAME), &bad_prg).await;
    let err = QuorixRaftLogStorage::open(Arc::clone(&storage), dir.clone())
        .await
        .err()
        .expect("corrupt purged must fail");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    write_raw_file(
        storage.as_ref(),
        &dir.join(PURGED_FILENAME),
        &files[&dir.join(PURGED_FILENAME)],
    )
    .await;

    // 4. Corrupt snapshot.bin -> open, get_current_snapshot, and install_snapshot must reject.
    let mut bad_snap = good_snap_bytes.clone();
    let flip_idx = bad_snap.len() / 2;
    bad_snap[flip_idx] ^= 0x80;
    let install_err = sm
        .install_snapshot(&snap.meta, Cursor::new(bad_snap.clone()))
        .await
        .expect_err("corrupt install_snapshot must fail");
    assert_eq!(install_err.kind(), io::ErrorKind::InvalidData);

    write_raw_file(storage.as_ref(), &dir.join(SNAPSHOT_FILENAME), &bad_snap).await;
    let open_snap_err = QuorixRaftStateMachine::open(Arc::clone(&storage), dir.clone())
        .await
        .err()
        .expect("corrupt snapshot open must fail");
    assert_eq!(open_snap_err.kind(), io::ErrorKind::InvalidData);
    let get_snap_err = sm
        .get_current_snapshot()
        .await
        .expect_err("corrupt get_current_snapshot must fail");
    assert_eq!(get_snap_err.kind(), io::ErrorKind::InvalidData);

    // 5. Corrupt raft_log.bin checksum -> inspect_log_file detects checksum mismatch.
    let mut bad_log = files[&dir.join(LOG_FILENAME)].clone();
    let flip_idx = bad_log.len() - 1;
    bad_log[flip_idx] ^= 0xAA;
    write_raw_file(storage.as_ref(), &dir.join(LOG_FILENAME), &bad_log).await;
    let report = inspect_log_file(storage.as_ref(), &dir)
        .await
        .expect("inspect_log_file");
    assert_eq!(report.valid_entries, 0);
    assert!(report.checksum_mismatch_offset.is_some());
    assert!(report.torn_tail_bytes > 0);

    // The damaged entry is recorded as committed: nothing is cut.
    let err = QuorixRaftLogStorage::open(Arc::clone(&storage), dir.clone())
        .await
        .err()
        .expect("a committed entry is not cut");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(err.to_string().contains("recorded as committed"), "{err}");
    assert_eq!(
        storage.snapshot_durable_files()[&dir.join(LOG_FILENAME)],
        bad_log
    );
}

#[test]
fn raft_command_protobuf_roundtrip() {
    let cases = vec![
        RaftCommand::Put {
            key: "cluster/meta".to_owned(),
            value: vec![1, 2, 3, 4],
        },
        RaftCommand::Delete {
            key: "cluster/old".to_owned(),
        },
        RaftCommand::RawMetadata {
            op: "put_mapping_delta".to_owned(),
            payload: b"{\"properties\":{}}".to_vec(),
        },
    ];
    for cmd in cases {
        let encoded = cmd.encode_proto();
        let decoded = RaftCommand::decode_proto(&encoded).expect("decode_proto");
        assert_eq!(decoded, cmd);
    }

    let err = RaftCommand::decode_proto(&[0x08, 0x63]).expect_err("unknown kind must fail");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

async fn entries_of(log_store: &mut QuorixRaftLogStorage<SimStorageIo>) -> Vec<(u64, QLogId)> {
    log_store
        .get_log_reader()
        .await
        .try_get_log_entries(..)
        .await
        .expect("entries")
        .into_iter()
        .map(|entry| (entry.log_id.index, entry.log_id))
        .collect()
}

/// A log against its model. Batches are appended, cut after and purged; then the last batch is
/// torn as a loss of power tears it (any of its sectors lost, any shorter length), which leaves
/// every earlier entry, or one bit of an earlier one is flipped, which is refused or harmless.
#[tokio::test]
async fn a_harmed_log_never_opens_without_an_entry_of_an_earlier_write() {
    const SECTOR: usize = 512;
    let dir = PathBuf::from("/raft");
    let path = dir.join(LOG_FILENAME);
    let mut torn_failures = Vec::new();
    let mut bit_failures = Vec::new();
    for seed in 1..=16_u64 {
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut below = move |limit: usize| (next_u64(&mut rng) % limit.max(1) as u64) as usize;
        let storage = Arc::new(SimStorageIo::new());
        storage.create_dir_all(&dir).expect("create_dir_all");
        let mut log_store = QuorixRaftLogStorage::open(Arc::clone(&storage), dir.clone())
            .await
            .expect("open");
        let mut next = 1_u64;
        let mut term = 1;
        let batch = |next: &mut u64, term: u64, below: &mut dyn FnMut(usize) -> usize| {
            (0..1 + below(4))
                .map(|_| {
                    *next += 1;
                    make_put_entry(term, 1, *next - 1, "k", vec![b'v'; below(700)])
                })
                .collect::<Vec<_>>()
        };
        for _ in 0..3 + below(4) {
            let entries = batch(&mut next, term, &mut below);
            append_acked(&mut log_store, entries).await.expect("append");
            let held = entries_of(&mut log_store).await;
            if held.len() > 3 && below(4) == 0 {
                let keep = held[held.len() - 2].1;
                log_store
                    .truncate_after(Some(keep))
                    .await
                    .expect("truncate");
                next = keep.index + 1;
                term += 1;
            } else if held.len() > 3 && below(5) == 0 {
                log_store.purge(held[1].1).await.expect("purge");
            }
        }
        let earlier = entries_of(&mut log_store).await;
        log_store
            .save_committed(earlier.last().map(|(_, id)| *id))
            .await
            .expect("committed");
        let synced = storage.snapshot_durable_files()[&path].clone();
        let last = batch(&mut next, term, &mut below);
        append_acked(&mut log_store, last)
            .await
            .expect("last append");
        let whole = storage.snapshot_durable_files()[&path].clone();
        let all = entries_of(&mut log_store).await;
        drop(log_store);

        let sectors: Vec<usize> = (synced.len() / SECTOR..=(whole.len() - 1) / SECTOR).collect();
        for case in 0..30 {
            let mut torn = whole.clone();
            for sector in &sectors {
                if below(2) == 0 {
                    let from = (sector * SECTOR).max(synced.len());
                    let to = ((sector + 1) * SECTOR).min(torn.len());
                    torn[from..to].fill(0);
                }
            }
            if case % 2 == 0 {
                torn.truncate(synced.len() + below(whole.len() - synced.len()));
            }
            write_raw_file(storage.as_ref(), &path, &torn).await;
            match QuorixRaftLogStorage::open(Arc::clone(&storage), dir.clone()).await {
                Ok(mut opened) => {
                    let found = entries_of(&mut opened).await;
                    if found.len() < earlier.len() || all.get(..found.len()) != Some(&found[..]) {
                        torn_failures.push(format!("seed {seed} case {case}: {found:?}"));
                    }
                }
                Err(err) => torn_failures.push(format!("seed {seed} case {case}: {err}")),
            }
        }
        for case in 0..40 {
            let mut flipped = whole.clone();
            let at = below(synced.len());
            flipped[at] ^= 1 << below(8);
            write_raw_file(storage.as_ref(), &path, &flipped).await;
            match QuorixRaftLogStorage::open(Arc::clone(&storage), dir.clone()).await {
                Ok(mut opened) => {
                    let found = entries_of(&mut opened).await;
                    if found.get(..earlier.len()) != Some(&earlier[..]) {
                        bit_failures.push(format!(
                            "seed {seed} byte {at} case {case}: {} of {} entries",
                            found.len(),
                            earlier.len()
                        ));
                    }
                }
                Err(_) => assert_eq!(storage.snapshot_durable_files()[&path], flipped),
            }
        }
    }
    assert!(
        torn_failures.is_empty() && bit_failures.is_empty(),
        "torn last batch: {} cases, flipped bit: {} cases; {:?} {:?}",
        torn_failures.len(),
        bit_failures.len(),
        torn_failures.first(),
        bit_failures.first()
    );
}
