//! Cross-backend `StorageIo` conformance suite.
//!
//! Runs the exact same behavioral and orphan-buffer reclamation suite against:
//! - macOS `arm64` native APFS (`F_NOCACHE` + `F_FULLFSYNC`)
//! - Linux `io_uring` (`O_DIRECT` + `RWF_DSYNC` / `IOSQE_IO_LINK`)
//! - Linux `seccomp` automatic fallback (`EPERM` / `ENOSYS`) and forced fallback pools

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn storage_io_type_bounds_and_backend_kind_labels() {
    use quorix_storage::{BlockingStorageIo, NativeStorageIo, StorageBackendKind, StorageIo};

    fn assert_storage_io<S: StorageIo + Clone + Send + Sync + 'static>() {}
    assert_storage_io::<BlockingStorageIo>();
    assert_storage_io::<NativeStorageIo>();

    assert_eq!(StorageBackendKind::LinuxIoUring.as_str(), "linux_io_uring");
    assert_eq!(
        StorageBackendKind::LinuxBlockingFallback.as_str(),
        "linux_blocking_fallback"
    );
    assert_eq!(StorageBackendKind::MacOsBlocking.as_str(), "macos_blocking");
}

#[cfg(all(not(miri), any(target_os = "linux", target_os = "macos")))]
mod suite {
    use std::future::Future;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::task::{Context, Waker};
    use std::time::{SystemTime, UNIX_EPOCH};

    use quorix_common::QuorixError;
    #[cfg(target_os = "macos")]
    use quorix_storage::BlockingStorageIo;
    use quorix_storage::{
        AlignedBuf, AlignedBufPool, NativeStorageIo, OpenFlags, PAGE_SIZE, RandomReadWrite,
        ReactorConfig, ReactorStats, StorageBackendKind, StorageIo, SyncMode,
    };
    use tokio::sync::Semaphore;

    struct XorShift64(u64);

    impl XorShift64 {
        fn new(seed: u64) -> Self {
            Self(if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            })
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock after epoch")
                .as_nanos();
            let pid = std::process::id();
            let path =
                std::env::temp_dir().join(format!("quorix_conformance_{name}_{pid}_{seq}_{nanos}"));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn fill_pattern(buf: &mut AlignedBuf, block_idx: usize) {
        buf.resize(PAGE_SIZE, 0);
        let seed = (block_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0xA5A5_5A5A_1234_5678;
        let mut rng = XorShift64::new(seed);
        for chunk in buf.as_mut_slice().as_chunks_mut::<8>().0 {
            *chunk = rng.next_u64().to_le_bytes();
        }
    }

    fn fill_tagged_block(buf: &mut AlignedBuf, block_idx: usize) {
        buf.resize(PAGE_SIZE, 0);
        let tag = (block_idx as u64) | 0xCAFE_0000_0000_0000;
        let slice = buf.as_mut_slice();
        slice[0..8].copy_from_slice(&tag.to_le_bytes());
        let mut rng = XorShift64::new(tag ^ 0xDEAD_BEEF_1122_3344);
        for chunk in slice[8..PAGE_SIZE - 8].as_chunks_mut::<8>().0 {
            *chunk = rng.next_u64().to_le_bytes();
        }
        let checksum = slice[0..PAGE_SIZE - 8]
            .iter()
            .fold(0xCBF2_9CE4_8422_2325u64, |acc, &b| {
                (acc ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
            });
        slice[PAGE_SIZE - 8..PAGE_SIZE].copy_from_slice(&checksum.to_le_bytes());
    }

    fn verify_tagged_or_zero(block: &[u8], block_idx: usize) {
        assert_eq!(block.len(), PAGE_SIZE);
        if block.iter().all(|&b| b == 0) {
            return;
        }
        let stored_tag = u64::from_le_bytes(block[0..8].try_into().expect("8B tag"));
        let expected_tag = (block_idx as u64) | 0xCAFE_0000_0000_0000;
        assert_eq!(stored_tag, expected_tag, "block {block_idx} tag mismatch");
        let expected_checksum = block[0..PAGE_SIZE - 8]
            .iter()
            .fold(0xCBF2_9CE4_8422_2325u64, |acc, &b| {
                (acc ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
            });
        let stored_checksum = u64::from_le_bytes(
            block[PAGE_SIZE - 8..PAGE_SIZE]
                .try_into()
                .expect("8B checksum"),
        );
        assert_eq!(
            stored_checksum, expected_checksum,
            "block {block_idx} checksum mismatch"
        );
    }

    async fn storage_io_conformance_suite<S, F, Fut>(
        storage: &S,
        label: &str,
        dir: &Path,
        stats: &Arc<ReactorStats>,
        mut wait_idle: F,
    ) where
        S: StorageIo,
        F: FnMut() -> Fut,
        Fut: Future<Output = ()>,
    {
        let pool = AlignedBufPool::with_capacity(128);

        // 1. open_direct flags semantics (create_new, duplicate failure, read_only, read_write).
        let dup_path = dir.join("dup.qseg");
        let dup_file = storage
            .open_direct(&dup_path, OpenFlags::create_new())
            .await
            .expect("create_new should succeed");
        drop(dup_file);
        assert!(
            matches!(
                storage
                    .open_direct(&dup_path, OpenFlags::create_new())
                    .await,
                Err(QuorixError::Io { .. })
            ),
            "duplicate create_new must fail"
        );
        storage.remove_file(&dup_path).await.expect("remove dup");

        // 2. preallocate_zeroed grow, verify zeros, overwrite, then shrink and verify zeros.
        let tmp_path = dir.join("seg_01.qseg.tmp");
        let final_path = dir.join("seg_01.qseg");
        let file = storage
            .open_direct(&tmp_path, OpenFlags::create_truncate())
            .await
            .expect("open_direct create_truncate");
        storage.fsync_dir(dir).await.expect("fsync_dir");

        const INITIAL_BLOCKS: usize = 64;
        const DATA_BLOCKS: usize = 32;
        storage
            .preallocate_zeroed(&file, (INITIAL_BLOCKS * PAGE_SIZE) as u64)
            .await
            .expect("preallocate 64 blocks");
        assert_eq!(
            file.len().await.expect("len after 64-block prealloc"),
            (INITIAL_BLOCKS * PAGE_SIZE) as u64
        );
        for idx in [0usize, 31, 63] {
            let (rres, rbuf) = file
                .read_at((idx * PAGE_SIZE) as u64, PAGE_SIZE, pool.acquire(PAGE_SIZE))
                .await;
            assert_eq!(rres.expect("read zero block"), PAGE_SIZE);
            assert!(rbuf.iter().all(|&b| b == 0));
        }

        // Write non-zero sentinel then re-preallocate to 32 blocks (shrink + zero).
        let mut dirty = pool.acquire(PAGE_SIZE);
        dirty.resize(PAGE_SIZE, 0xEE);
        let (wr, _) = file.write_at(0, dirty, SyncMode::None).await;
        assert_eq!(wr.expect("write sentinel"), PAGE_SIZE);

        storage
            .preallocate_zeroed(&file, (DATA_BLOCKS * PAGE_SIZE) as u64)
            .await
            .expect("re-preallocate 32 blocks");
        assert_eq!(
            file.len().await.expect("len after shrink prealloc"),
            (DATA_BLOCKS * PAGE_SIZE) as u64
        );
        let (rres, rbuf) = file.read_at(0, PAGE_SIZE, pool.acquire(PAGE_SIZE)).await;
        assert_eq!(rres.expect("read zeroed after re-prealloc"), PAGE_SIZE);
        assert!(rbuf.iter().all(|&b| b == 0));
        drop(rbuf);

        // 3. write_at (None + Dsync), empty writes (None + Dsync), and fsync.
        let mut expected = vec![0u8; DATA_BLOCKS * PAGE_SIZE];
        for idx in 0..DATA_BLOCKS {
            let mut wbuf = pool.acquire(PAGE_SIZE);
            fill_pattern(&mut wbuf, idx);
            expected[idx * PAGE_SIZE..(idx + 1) * PAGE_SIZE].copy_from_slice(&wbuf);
            let sync = if idx % 8 == 0 {
                SyncMode::Dsync
            } else {
                SyncMode::None
            };
            let (res, _) = file.write_at((idx * PAGE_SIZE) as u64, wbuf, sync).await;
            assert_eq!(res.expect("write_at"), PAGE_SIZE);
        }
        let (e1, _) = file
            .write_at(0, pool.acquire(PAGE_SIZE), SyncMode::None)
            .await;
        assert_eq!(e1.expect("empty write None"), 0);
        let (e2, _) = file
            .write_at(0, pool.acquire(PAGE_SIZE), SyncMode::Dsync)
            .await;
        assert_eq!(e2.expect("empty write Dsync"), 0);
        file.fsync().await.expect("fsync");

        // 4. read_at (aligned, EOF, len==0, oversized error preserving buffer).
        let (rres, rbuf) = file
            .read_at((5 * PAGE_SIZE) as u64, PAGE_SIZE, pool.acquire(PAGE_SIZE))
            .await;
        assert_eq!(rres.expect("read_at block 5"), PAGE_SIZE);
        assert_eq!(rbuf.as_slice(), &expected[5 * PAGE_SIZE..6 * PAGE_SIZE]);
        drop(rbuf);

        let (eof_res, eof_buf) = file
            .read_at(
                (DATA_BLOCKS * PAGE_SIZE) as u64,
                PAGE_SIZE,
                pool.acquire(PAGE_SIZE),
            )
            .await;
        assert_eq!(eof_res.expect("read_at EOF"), 0);
        assert!(eof_buf.is_empty());
        drop(eof_buf);

        let (zero_res, zero_buf) = file.read_at(0, 0, pool.acquire(PAGE_SIZE)).await;
        assert_eq!(zero_res.expect("read_at len 0"), 0);
        assert!(zero_buf.is_empty());
        drop(zero_buf);

        let (over_res, over_buf) = file
            .read_at(0, PAGE_SIZE + 1, pool.acquire(PAGE_SIZE))
            .await;
        assert!(matches!(over_res, Err(QuorixError::IllegalArgument { .. })));
        drop(over_buf);

        // Reopen with read_only and read_write flags.
        let ro_file = storage
            .open_direct(&tmp_path, OpenFlags::read_only())
            .await
            .expect("open_direct read_only");
        let (ro_res, ro_buf) = ro_file.read_at(0, PAGE_SIZE, pool.acquire(PAGE_SIZE)).await;
        assert_eq!(ro_res.expect("read_only read"), PAGE_SIZE);
        assert_eq!(ro_buf.as_slice(), &expected[0..PAGE_SIZE]);
        drop(ro_buf);
        drop(ro_file);

        let rw_file = storage
            .open_direct(&tmp_path, OpenFlags::read_write())
            .await
            .expect("open_direct read_write");
        let (rw_res, rw_buf) = rw_file
            .read_at(
                ((DATA_BLOCKS - 1) * PAGE_SIZE) as u64,
                PAGE_SIZE,
                pool.acquire(PAGE_SIZE),
            )
            .await;
        assert_eq!(rw_res.expect("read_write read"), PAGE_SIZE);
        assert_eq!(
            rw_buf.as_slice(),
            &expected[(DATA_BLOCKS - 1) * PAGE_SIZE..DATA_BLOCKS * PAGE_SIZE]
        );
        drop(rw_buf);
        drop(rw_file);

        // 5. read_batch (empty, 32-op randomized, mixed valid/zero/oversized).
        assert!(file.read_batch(Vec::new()).await.is_empty());

        let mut rng = XorShift64::new(0xABCD_EF01_2345_6789);
        let indices: Vec<usize> = (0..32)
            .map(|_| (rng.next_u64() as usize) % DATA_BLOCKS)
            .collect();
        let ops: Vec<(u64, usize, AlignedBuf)> = indices
            .iter()
            .map(|&idx| ((idx * PAGE_SIZE) as u64, PAGE_SIZE, pool.acquire(PAGE_SIZE)))
            .collect();
        let batch_out = file.read_batch(ops).await;
        assert_eq!(batch_out.len(), 32);
        for (i, (res, buf)) in batch_out.into_iter().enumerate() {
            let idx = indices[i];
            assert_eq!(res.expect("batch read"), PAGE_SIZE);
            assert_eq!(
                buf.as_slice(),
                &expected[idx * PAGE_SIZE..(idx + 1) * PAGE_SIZE]
            );
        }

        let mixed = vec![
            (0u64, PAGE_SIZE, pool.acquire(PAGE_SIZE)),
            (PAGE_SIZE as u64, 0usize, pool.acquire(PAGE_SIZE)),
            (0u64, PAGE_SIZE + 1, pool.acquire(PAGE_SIZE)),
            ((3 * PAGE_SIZE) as u64, PAGE_SIZE, pool.acquire(PAGE_SIZE)),
        ];
        let mixed_out = file.read_batch(mixed).await;
        assert_eq!(mixed_out.len(), 4);
        assert_eq!(mixed_out[0].0.as_ref().copied().expect("slot 0"), PAGE_SIZE);
        assert_eq!(mixed_out[0].1.as_slice(), &expected[0..PAGE_SIZE]);
        assert_eq!(mixed_out[1].0.as_ref().copied().expect("slot 1"), 0);
        assert!(mixed_out[1].1.is_empty());
        assert!(matches!(
            mixed_out[2].0,
            Err(QuorixError::IllegalArgument { .. })
        ));
        assert_eq!(mixed_out[3].0.as_ref().copied().expect("slot 3"), PAGE_SIZE);
        assert_eq!(
            mixed_out[3].1.as_slice(),
            &expected[3 * PAGE_SIZE..4 * PAGE_SIZE]
        );
        drop(mixed_out);
        drop(file);

        // 6. atomic_rename (new target + overwrite existing) & fsync_dir.
        storage
            .atomic_rename(&tmp_path, &final_path)
            .await
            .expect("atomic_rename tmp -> final");
        storage
            .fsync_dir(dir)
            .await
            .expect("fsync_dir after rename");

        let ov_path = dir.join("overwrite.qseg");
        let ov_tmp = dir.join("overwrite.qseg.tmp");
        let ov_old = storage
            .open_buffered(&ov_path, OpenFlags::create_truncate())
            .await
            .expect("create overwrite target");
        let mut old_buf = pool.acquire(PAGE_SIZE);
        old_buf.write_from_slice(b"old-commit").expect("fits");
        let (ow, _) = ov_old.write_at(0, old_buf, SyncMode::Dsync).await;
        assert_eq!(ow.expect("old write"), 10);
        drop(ov_old);

        let ov_new = storage
            .open_buffered(&ov_tmp, OpenFlags::create_truncate())
            .await
            .expect("create overwrite tmp");
        let mut new_buf = pool.acquire(PAGE_SIZE);
        new_buf.write_from_slice(b"new-commit").expect("fits");
        let (nw, _) = ov_new.write_at(0, new_buf, SyncMode::Dsync).await;
        assert_eq!(nw.expect("new write"), 10);
        drop(ov_new);

        storage
            .atomic_rename(&ov_tmp, &ov_path)
            .await
            .expect("atomic_rename overwrite");
        storage.fsync_dir(dir).await.expect("fsync_dir overwrite");
        let ov_mapped = storage
            .mmap_read_only(&ov_path)
            .await
            .expect("mmap overwritten");
        assert!(ov_mapped.is_mmap());
        assert_eq!(ov_mapped.as_slice(), b"new-commit");
        drop(ov_mapped);

        // 7. mmap_read_only on committed segment and on zero-byte empty file.
        let mapped = storage
            .mmap_read_only(&final_path)
            .await
            .expect("mmap_read_only final");
        assert!(mapped.is_mmap());
        assert_eq!(mapped.as_slice(), expected.as_slice());
        drop(mapped);

        let empty_path = dir.join("empty.qseg");
        let empty_file = storage
            .open_buffered(&empty_path, OpenFlags::create_truncate())
            .await
            .expect("create empty file");
        empty_file.fsync().await.expect("fsync empty");
        drop(empty_file);
        let empty_mapped = storage
            .mmap_read_only(&empty_path)
            .await
            .expect("mmap empty file");
        assert!(!empty_mapped.is_mmap());
        assert!(empty_mapped.is_empty());
        drop(empty_mapped);

        // 8. open_buffered with unaligned offsets/lengths and non-page-multiple preallocate_zeroed.
        let buf_path = dir.join("buffered.dat");
        let bfile = storage
            .open_buffered(&buf_path, OpenFlags::create_truncate())
            .await
            .expect("open_buffered");
        let mut bbuf = pool.acquire(PAGE_SIZE);
        bbuf.write_from_slice(b"hello-quorix-storage")
            .expect("fits");
        let (bw, _) = bfile.write_at(0, bbuf, SyncMode::Dsync).await;
        assert_eq!(bw.expect("buffered write"), 20);
        let (br, rb) = bfile.read_at(6, 6, pool.acquire(PAGE_SIZE)).await;
        assert_eq!(br.expect("buffered unaligned read"), 6);
        assert_eq!(rb.as_slice(), b"quorix");
        drop(rb);
        let (beof, beof_buf) = bfile.read_at(99, 16, pool.acquire(PAGE_SIZE)).await;
        assert_eq!(beof.expect("buffered EOF"), 0);
        assert!(beof_buf.is_empty());
        drop(beof_buf);

        storage
            .preallocate_zeroed(&bfile, 5000)
            .await
            .expect("unaligned preallocate_zeroed");
        assert_eq!(bfile.len().await.expect("buffered len"), 5000);
        let (zres, zbuf) = bfile.read_at(0, 4096, pool.acquire(PAGE_SIZE)).await;
        assert_eq!(zres.expect("read zero head"), 4096);
        assert!(zbuf.iter().all(|&b| b == 0));
        drop(zbuf);
        let (zres2, zbuf2) = bfile.read_at(4096, 1024, pool.acquire(PAGE_SIZE)).await;
        assert_eq!(zres2.expect("read zero tail"), 904);
        assert!(zbuf2.iter().all(|&b| b == 0));
        drop(zbuf2);
        drop(bfile);

        // 9. read_dir (sorted) and remove_file (success + missing error).
        let entries = storage.read_dir(dir).await.expect("read_dir");
        assert_eq!(
            entries,
            vec![
                buf_path.clone(),
                empty_path.clone(),
                ov_path.clone(),
                final_path.clone(),
            ]
        );
        storage
            .remove_file(&buf_path)
            .await
            .expect("remove buffered");
        storage
            .remove_file(&empty_path)
            .await
            .expect("remove empty");
        storage.remove_file(&ov_path).await.expect("remove ov");
        assert!(matches!(
            storage.remove_file(&buf_path).await,
            Err(QuorixError::Io { .. })
        ));
        let entries_after = storage.read_dir(dir).await.expect("read_dir after");
        assert_eq!(entries_after, vec![final_path.clone()]);

        // 10. Concurrent Future-drop orphan reclamation stress (2,000 ops, concurrency 64).
        const TOTAL_OPS: usize = 2_000;
        const FIXTURE_BLOCKS: usize = 32;
        const SCRATCH_BLOCKS: usize = 64;
        const CONCURRENCY: usize = 64;

        let fixture = Arc::new(
            storage
                .open_direct(&final_path, OpenFlags::read_only())
                .await
                .expect("open fixture"),
        );
        let scratch = Arc::new(
            storage
                .open_direct(&dir.join("scratch.bin"), OpenFlags::create_truncate())
                .await
                .expect("open scratch"),
        );
        storage
            .preallocate_zeroed(&scratch, (SCRATCH_BLOCKS * PAGE_SIZE) as u64)
            .await
            .expect("scratch preallocate");

        let expected_fixture = Arc::new(expected);
        let orphan_before = stats.orphan_reclaimed();
        let sem = Arc::new(Semaphore::new(CONCURRENCY));
        let mut join_set = tokio::task::JoinSet::new();
        let mut stress_rng = XorShift64::new(0x2026_1218_5EED_CAFE);

        for op_idx in 0..TOTAL_OPS {
            let permit = Arc::clone(&sem).acquire_owned().await.expect("sem");
            let p = Arc::clone(&pool);
            let fix = Arc::clone(&fixture);
            let scr = Arc::clone(&scratch);
            let exp = Arc::clone(&expected_fixture);

            let r = stress_rng.next_u64();
            let op_kind = (r % 100) as usize;
            let cancel_mode = ((r >> 8) % 100) as usize;
            let block_idx = ((r >> 16) as usize) % FIXTURE_BLOCKS;
            let scratch_idx = ((r >> 24) as usize) % SCRATCH_BLOCKS;

            let handle = join_set.spawn(async move {
                let _permit = permit;

                if cancel_mode < 20 {
                    let mut cx = Context::from_waker(Waker::noop());
                    match op_kind {
                        0..=39 => {
                            let mut fut = Box::pin(fix.read_at(
                                (block_idx * PAGE_SIZE) as u64,
                                PAGE_SIZE,
                                p.acquire(PAGE_SIZE),
                            ));
                            let _ = fut.as_mut().poll(&mut cx);
                        }
                        40..=69 => {
                            let batch_ops = (0..4)
                                .map(|k| {
                                    let b = (block_idx + k) % FIXTURE_BLOCKS;
                                    ((b * PAGE_SIZE) as u64, PAGE_SIZE, p.acquire(PAGE_SIZE))
                                })
                                .collect();
                            let mut fut = Box::pin(fix.read_batch(batch_ops));
                            let _ = fut.as_mut().poll(&mut cx);
                        }
                        _ => {
                            let mut buf = p.acquire(PAGE_SIZE);
                            fill_tagged_block(&mut buf, scratch_idx);
                            let sync = if op_idx % 8 == 0 {
                                SyncMode::Dsync
                            } else {
                                SyncMode::None
                            };
                            let mut fut =
                                Box::pin(scr.write_at((scratch_idx * PAGE_SIZE) as u64, buf, sync));
                            let _ = fut.as_mut().poll(&mut cx);
                        }
                    }
                    return;
                }

                if cancel_mode < 40 {
                    match op_kind {
                        0..=39 => {
                            let fut = fix.read_at(
                                (block_idx * PAGE_SIZE) as u64,
                                PAGE_SIZE,
                                p.acquire(PAGE_SIZE),
                            );
                            tokio::pin!(fut);
                            tokio::select! {
                                biased;
                                _ = tokio::task::yield_now() => {}
                                (res, out) = &mut fut => {
                                    assert_eq!(res.expect("select read_at"), PAGE_SIZE);
                                    assert_eq!(
                                        out.as_slice(),
                                        &exp[block_idx * PAGE_SIZE..(block_idx + 1) * PAGE_SIZE]
                                    );
                                }
                            }
                        }
                        40..=69 => {
                            let batch_ops = (0..4)
                                .map(|k| {
                                    let b = (block_idx + k) % FIXTURE_BLOCKS;
                                    ((b * PAGE_SIZE) as u64, PAGE_SIZE, p.acquire(PAGE_SIZE))
                                })
                                .collect();
                            let fut = fix.read_batch(batch_ops);
                            tokio::pin!(fut);
                            tokio::select! {
                                biased;
                                _ = tokio::task::yield_now() => {}
                                results = &mut fut => {
                                    for (k, (res, out)) in results.into_iter().enumerate() {
                                        let b = (block_idx + k) % FIXTURE_BLOCKS;
                                        assert_eq!(res.expect("select read_batch"), PAGE_SIZE);
                                        assert_eq!(
                                            out.as_slice(),
                                            &exp[b * PAGE_SIZE..(b + 1) * PAGE_SIZE]
                                        );
                                    }
                                }
                            }
                        }
                        _ => {
                            let mut buf = p.acquire(PAGE_SIZE);
                            fill_tagged_block(&mut buf, scratch_idx);
                            let fut = scr.write_at(
                                (scratch_idx * PAGE_SIZE) as u64,
                                buf,
                                SyncMode::Dsync,
                            );
                            tokio::pin!(fut);
                            tokio::select! {
                                biased;
                                _ = tokio::task::yield_now() => {}
                                (res, _) = &mut fut => {
                                    assert_eq!(res.expect("select write_at"), PAGE_SIZE);
                                }
                            }
                        }
                    }
                    return;
                }

                match op_kind {
                    0..=39 => {
                        let (res, out) = fix
                            .read_at(
                                (block_idx * PAGE_SIZE) as u64,
                                PAGE_SIZE,
                                p.acquire(PAGE_SIZE),
                            )
                            .await;
                        assert_eq!(res.expect("read_at"), PAGE_SIZE);
                        assert_eq!(
                            out.as_slice(),
                            &exp[block_idx * PAGE_SIZE..(block_idx + 1) * PAGE_SIZE]
                        );
                    }
                    40..=69 => {
                        let batch_ops = (0..4)
                            .map(|k| {
                                let b = (block_idx + k) % FIXTURE_BLOCKS;
                                ((b * PAGE_SIZE) as u64, PAGE_SIZE, p.acquire(PAGE_SIZE))
                            })
                            .collect();
                        let results = fix.read_batch(batch_ops).await;
                        for (k, (res, out)) in results.into_iter().enumerate() {
                            let b = (block_idx + k) % FIXTURE_BLOCKS;
                            assert_eq!(res.expect("read_batch"), PAGE_SIZE);
                            assert_eq!(out.as_slice(), &exp[b * PAGE_SIZE..(b + 1) * PAGE_SIZE]);
                        }
                    }
                    _ => {
                        let mut buf = p.acquire(PAGE_SIZE);
                        fill_tagged_block(&mut buf, scratch_idx);
                        let sync = if op_idx % 8 == 0 {
                            SyncMode::Dsync
                        } else {
                            SyncMode::None
                        };
                        let (res, _) = scr
                            .write_at((scratch_idx * PAGE_SIZE) as u64, buf, sync)
                            .await;
                        assert_eq!(res.expect("write_at"), PAGE_SIZE);
                    }
                }
            });

            if (40..50).contains(&cancel_mode) {
                if op_idx % 3 == 0 {
                    tokio::task::yield_now().await;
                }
                handle.abort();
            }
        }

        while let Some(res) = join_set.join_next().await {
            if let Err(err) = res {
                assert!(err.is_cancelled(), "task panicked under stress: {err}");
            }
        }

        wait_idle().await;
        let snap = stats.snapshot();
        assert_eq!(snap.inflight, 0, "[{label}] expected 0 inflight: {snap:?}");
        // Whether a dropped request is still in flight depends on speed; the slab unit tests
        // count orphan reclamation deterministically.
        assert!(
            snap.orphan_reclaimed >= orphan_before,
            "[{label}] orphan counter went backwards: {snap:?}"
        );
        assert_eq!(
            pool.stats().checked_out,
            0,
            "[{label}] leaked AlignedBufs: {:?}",
            pool.stats()
        );

        for idx in 0..FIXTURE_BLOCKS {
            let (res, buf) = fixture
                .read_at((idx * PAGE_SIZE) as u64, PAGE_SIZE, pool.acquire(PAGE_SIZE))
                .await;
            assert_eq!(res.expect("verify fixture"), PAGE_SIZE);
            assert_eq!(
                buf.as_slice(),
                &expected_fixture[idx * PAGE_SIZE..(idx + 1) * PAGE_SIZE]
            );
        }

        for idx in 0..SCRATCH_BLOCKS {
            let (res, buf) = scratch
                .read_at((idx * PAGE_SIZE) as u64, PAGE_SIZE, pool.acquire(PAGE_SIZE))
                .await;
            assert_eq!(res.expect("verify scratch"), PAGE_SIZE);
            verify_tagged_or_zero(buf.as_slice(), idx);
        }

        wait_idle().await;
        pool.clear();
        assert_eq!(pool.stats().checked_out, 0);
        assert_eq!(pool.stats().allocated, pool.stats().deallocated);
        eprintln!("[conformance:{label}] passed stats={snap:?}");
    }

    #[cfg(target_os = "macos")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn macos_native_storage_io_conformance_and_apfs_nocache_fullfsync() {
        let dir = TempDir::new("macos_native");
        let storage = NativeStorageIo::new(ReactorConfig::default().with_worker_count(2))
            .expect("NativeStorageIo::new on macOS");
        assert_eq!(storage.backend_kind(), StorageBackendKind::MacOsBlocking);
        assert_eq!(storage.fallback_reason(), None);

        let apfs_file = storage
            .open_direct(&dir.path.join("apfs_probe.qwal"), OpenFlags::create_new())
            .await
            .expect("open_direct on APFS");
        assert!(
            apfs_file.is_direct_io(),
            "expected F_NOCACHE to succeed on APFS"
        );
        apfs_file.fsync().await.expect("F_FULLFSYNC file");
        storage.fsync_dir(&dir.path).await.expect("F_FULLFSYNC dir");
        drop(apfs_file);
        storage
            .remove_file(&dir.path.join("apfs_probe.qwal"))
            .await
            .expect("remove probe");

        let stats = Arc::clone(storage.stats());
        storage_io_conformance_suite(&storage, "macos_native", &dir.path, &stats, || {
            storage.wait_idle()
        })
        .await;
        storage.shutdown();
    }

    #[cfg(target_os = "macos")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn macos_blocking_storage_io_conformance() {
        let dir = TempDir::new("macos_blocking");
        let storage = BlockingStorageIo::new(ReactorConfig::default().with_worker_count(2))
            .expect("BlockingStorageIo::new on macOS");
        let stats = Arc::clone(storage.stats());
        storage_io_conformance_suite(&storage, "macos_blocking", &dir.path, &stats, || {
            storage.wait_idle()
        })
        .await;
        storage.shutdown();
    }

    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn linux_native_probe_conformance() {
        let dir = TempDir::new("linux_native");
        let storage = NativeStorageIo::new(ReactorConfig::default().with_worker_count(2))
            .expect("NativeStorageIo::new on Linux");

        if std::env::var("QUORIX_EXPECT_SECCOMP_FALLBACK").as_deref() == Ok("1") {
            assert_eq!(
                storage.backend_kind(),
                StorageBackendKind::LinuxBlockingFallback
            );
            assert!(
                matches!(
                    storage.fallback_reason(),
                    Some(libc::EPERM) | Some(libc::ENOSYS)
                ),
                "expected EPERM or ENOSYS fallback_reason, got {:?}",
                storage.fallback_reason()
            );
        }
        if std::env::var("QUORIX_EXPECT_IO_URING").as_deref() == Ok("1") {
            assert_eq!(storage.backend_kind(), StorageBackendKind::LinuxIoUring);
            assert_eq!(storage.fallback_reason(), None);
        }

        eprintln!(
            "[conformance:linux_native] backend={} fallback_reason={:?}",
            storage.backend_kind(),
            storage.fallback_reason()
        );
        let stats = Arc::clone(storage.stats());
        storage_io_conformance_suite(
            &storage,
            storage.backend_kind().as_str(),
            &dir.path,
            &stats,
            || storage.wait_idle(),
        )
        .await;
        storage.shutdown();
    }

    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn linux_forced_fallback_conformance() {
        let dir = TempDir::new("linux_forced_fallback");
        let storage =
            NativeStorageIo::new_forced_fallback(ReactorConfig::default().with_worker_count(2))
                .expect("NativeStorageIo::new_forced_fallback on Linux");
        assert_eq!(
            storage.backend_kind(),
            StorageBackendKind::LinuxBlockingFallback
        );
        assert_eq!(storage.fallback_reason(), None);

        let stats = Arc::clone(storage.stats());
        storage_io_conformance_suite(&storage, "linux_forced_fallback", &dir.path, &stats, || {
            storage.wait_idle()
        })
        .await;
        storage.shutdown();
    }

    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn linux_uring_direct_conformance() {
        use quorix_storage::LinuxUringStorageIo;

        let storage =
            match LinuxUringStorageIo::probe_and_new(ReactorConfig::default().with_worker_count(2))
            {
                Ok(uring) => uring,
                Err(err) if err.is_unavailable() => {
                    if std::env::var("QUORIX_EXPECT_IO_URING").as_deref() == Ok("1") {
                        panic!("QUORIX_EXPECT_IO_URING=1 but io_uring unavailable: {err}");
                    }
                    eprintln!("[conformance:linux_io_uring_direct] skipped under seccomp: {err}");
                    return;
                }
                Err(err) => panic!("unexpected io_uring init error: {err}"),
            };

        let dir = TempDir::new("linux_uring_direct");
        let stats = Arc::clone(storage.stats());
        storage_io_conformance_suite(&storage, "linux_io_uring_direct", &dir.path, &stats, || {
            storage.wait_idle()
        })
        .await;
        storage.shutdown();
    }
}
