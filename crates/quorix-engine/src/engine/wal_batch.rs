use super::*;

/// Maximum number of `_bulk` requests allowed to wait concurrently under real-memory pressure.
pub const MAX_PRESSURE_WAITERS: usize = 64;

/// RAII slot in [`SingleNodeEngine::pressure_waiters`], released even if the future is cancelled.
pub struct PressureWaiterGuard<'a>(&'a AtomicUsize);

impl Drop for PressureWaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Non-sleeping outcome of one real-memory pressure check and optional relief step.
pub enum MemoryPressureAction {
    /// Usage is normal; proceed immediately.
    Proceed,
    /// Usage is at `Soft`; sleep asynchronously for the duration, then proceed.
    Pace(Duration),
    /// Usage stayed at `Hard`; sleep asynchronously and retry until deadline or reject with `429`.
    WaitHard { used: u64, limit: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PressureFlushOutcome {
    Flushed(usize),
    Busy,
    NothingFound,
}

impl SingleNodeEngine {
    /// Flushes up to `max_flushes` idle buffers from the largest non-empty pools across the node,
    /// scanning all shards directly so tiny pools that never crossed a bucket boundary are still
    /// found under memory pressure. Holds one node-wide [`quorix_index::NodeFlushPermit`] for the
    /// whole flush call so slow flushes that outlive an HTTP timeout cannot pile up.
    pub(super) fn flush_largest_active_pools(&self, max_flushes: usize) -> PressureFlushOutcome {
        let Some(_permit) = self.write_budget.try_acquire_flush_permit() else {
            return PressureFlushOutcome::Busy;
        };
        let shards: Vec<_> = {
            let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
            let mut active: Vec<(Arc<IndexShard>, usize)> = indices
                .values()
                .flat_map(|s| s.iter())
                .filter_map(|s| {
                    let bytes = s.pool.active_buffered_bytes();
                    (bytes > 0).then(|| (Arc::clone(s), bytes))
                })
                .collect();
            active.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
            active.into_iter().map(|(s, _)| s).collect()
        };
        if shards.is_empty() {
            return PressureFlushOutcome::NothingFound;
        }
        #[cfg(test)]
        let hook = self
            .test_before_pressure_flush
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        #[cfg(test)]
        if let Some(hook) = hook {
            hook();
        }
        let mut flushed = 0usize;
        for shard in shards {
            if flushed >= max_flushes {
                break;
            }
            match shard.pool.flush_largest() {
                Ok(Some(_)) => flushed += 1,
                Ok(None) => {}
                Err(err) => {
                    eprintln!(
                        "component=engine event=pressure_flush_failed index={} shard={} err={err}",
                        shard.name, shard.key.shard,
                    );
                }
            }
        }
        if flushed > 0 {
            PressureFlushOutcome::Flushed(flushed)
        } else {
            PressureFlushOutcome::NothingFound
        }
    }

    /// Computes progressive writer pacing between `Soft` (`65%`) and `Hard` (`80%`) so ingest
    /// slows down smoothly before hitting `Hard` rejection (`5 ms` to `40 ms`).
    pub(super) const fn soft_pressure_pace_ms(used_bytes: u64, limit_bytes: u64) -> u64 {
        const MIN_PACE_MS: u64 = 5;
        const MAX_PACE_MS: u64 = 40;
        if limit_bytes == 0 {
            return 0;
        }
        let soft = ((limit_bytes as u128) * (quorix_common::REAL_MEMORY_SOFT_RATIO_PCT as u128)
            / 100) as u64;
        let hard = ((limit_bytes as u128) * (quorix_common::REAL_MEMORY_HARD_RATIO_PCT as u128)
            / 100) as u64;
        let span = hard.saturating_sub(soft);
        if span == 0 || used_bytes < soft {
            return 0;
        }
        let over_raw = used_bytes.saturating_sub(soft);
        let over = if over_raw < span { over_raw } else { span };
        MIN_PACE_MS
            + ((over as u128) * ((MAX_PACE_MS - MIN_PACE_MS) as u128) / (span as u128)) as u64
    }

    pub(super) fn request_rate_limited_pressure_trim(&self) {
        static ANCHOR: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        static LAST_TRIM_MS: AtomicU64 = AtomicU64::new(0);
        const COOLDOWN_MS: u64 = 100;

        let now_ms = u64::try_from(ANCHOR.get_or_init(Instant::now).elapsed().as_millis())
            .unwrap_or(u64::MAX)
            .max(1);
        let prev = LAST_TRIM_MS.load(Ordering::Relaxed);
        if prev != 0 && now_ms.saturating_sub(prev) < COOLDOWN_MS {
            return;
        }
        if LAST_TRIM_MS
            .compare_exchange(prev, now_ms, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            quorix_common::memory_trim::request_collect();
            self.pools.wake_for_trim();
        }
    }

    /// Samples real-memory pressure (or the test override when set).
    #[inline]
    pub fn sample_bulk_memory_pressure(
        &self,
        refresh: bool,
    ) -> (quorix_common::MemoryPressureLevel, u64, u64) {
        #[cfg(any(test, feature = "test-support"))]
        if let Some(forced) = *self
            .test_pressure_override
            .lock()
            .unwrap_or_else(|p| p.into_inner())
        {
            return forced;
        }
        let breakers = self.breaker_registry();
        if refresh {
            breakers.refresh_memory_pressure_level()
        } else {
            breakers.memory_pressure_level()
        }
    }

    /// Returns `true` while any shard still holds write-buffer bytes or has a cooperative flush
    /// in flight; when nothing can be freed, pressure checks let writes proceed so a node can
    /// never reject writes forever.
    pub fn has_freeable_write_memory(&self) -> bool {
        #[cfg(any(test, feature = "test-support"))]
        if self
            .test_pressure_override
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
        {
            return true;
        }
        self.write_budget.has_freeable_memory()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn set_test_pressure_override(
        &self,
        override_val: Option<(quorix_common::MemoryPressureLevel, u64, u64)>,
    ) {
        *self
            .test_pressure_override
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = override_val;
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn set_test_pressure_gate(&self, rx: Option<tokio::sync::watch::Receiver<bool>>) {
        *self
            .test_pressure_gate
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = rx;
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn test_pressure_gate(&self) -> Option<tokio::sync::watch::Receiver<bool>> {
        self.test_pressure_gate
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub const fn test_pressure_waiters_full(&self) -> &tokio::sync::Notify {
        &self.test_pressure_waiters_full
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn pressure_waiters_count(&self) -> usize {
        self.pressure_waiters.load(Ordering::Acquire)
    }

    /// Acquires one slot in the bounded queue of `_bulk` requests waiting under real-memory
    /// pressure; beyond [`MAX_PRESSURE_WAITERS`] rejects immediately with HTTP `429`.
    pub fn try_acquire_pressure_waiter(&self) -> QuorixResult<PressureWaiterGuard<'_>> {
        let mut cur = self.pressure_waiters.load(Ordering::Acquire);
        loop {
            if cur >= MAX_PRESSURE_WAITERS {
                return Err(QuorixError::RejectedExecution {
                    reason: format!(
                        "bulk memory-pressure wait queue is full ({MAX_PRESSURE_WAITERS}); retry bulk request"
                    ),
                });
            }
            match self.pressure_waiters.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    #[cfg(any(test, feature = "test-support"))]
                    if cur + 1 == MAX_PRESSURE_WAITERS {
                        self.test_pressure_waiters_full.notify_one();
                    }
                    return Ok(PressureWaiterGuard(&self.pressure_waiters));
                }
                Err(observed) => cur = observed,
            }
        }
    }

    /// Performs one non-sleeping real-memory pressure check and optional relief step (rate-limited
    /// allocator trim and flushing up to `max_flushes` idle buffers from the largest active pools).
    /// Waiting/pacing must happen asynchronously in `op_bulk` so `spawn_blocking` threads never
    /// sleep and searches cannot starve.
    pub fn check_bulk_memory_pressure_once(&self, max_flushes: usize) -> MemoryPressureAction {
        let (mut level, _, limit) = self.sample_bulk_memory_pressure(false);
        if level == quorix_common::MemoryPressureLevel::Normal || !self.has_freeable_write_memory()
        {
            return MemoryPressureAction::Proceed;
        }
        self.request_rate_limited_pressure_trim();
        quorix_common::memory_trim::run_requested_collect();
        let mut used;
        (level, used, _) = self.sample_bulk_memory_pressure(true);
        if level == quorix_common::MemoryPressureLevel::Normal || !self.has_freeable_write_memory()
        {
            return MemoryPressureAction::Proceed;
        }
        if max_flushes > 0 {
            let outcome = self.flush_largest_active_pools(max_flushes);
            if outcome == PressureFlushOutcome::NothingFound
                && self.write_budget.in_flight_flushes() == 0
            {
                return MemoryPressureAction::Proceed;
            }
            if matches!(outcome, PressureFlushOutcome::Flushed(_)) {
                self.request_rate_limited_pressure_trim();
                quorix_common::memory_trim::run_requested_collect();
            }
            (level, used, _) = self.sample_bulk_memory_pressure(true);
        }
        if !self.has_freeable_write_memory() {
            return MemoryPressureAction::Proceed;
        }
        match level {
            quorix_common::MemoryPressureLevel::Normal => MemoryPressureAction::Proceed,
            quorix_common::MemoryPressureLevel::Soft => MemoryPressureAction::Pace(
                Duration::from_millis(Self::soft_pressure_pace_ms(used, limit)),
            ),
            quorix_common::MemoryPressureLevel::Hard => {
                MemoryPressureAction::WaitHard { used, limit }
            }
        }
    }

    /// Group-commits the WAL records that a `_bulk` request queued (one call per shard unit) and
    /// replicates every unit whose WAL append succeeded. Units whose WAL append failed are not
    /// sent to replicas, do not move checkpoints, are failed locally (stopping merges and
    /// refusing future writes/flushes/commits so the poisoned DWPT is never persisted), and are
    /// reported to the cluster hook as tragic primary failures.
    pub fn flush_wal_batch(&self, mut batch: WriteBatch) -> QuorixResult<FlushOutcome> {
        let wal = std::mem::take(&mut batch.wal);
        let wal_instances = std::mem::take(&mut batch.wal_instances);
        let mut wal_errors = BTreeMap::new();
        let mut failed_instances = BTreeMap::new();
        let instance_err = |index: &str, shard: u32| QuorixError::ServiceUnavailable {
            reason: format!(
                "shard [{index}][{shard}] was reopened or detached before its WAL append ran"
            ),
        };
        if let Some(p) = &self.persistence
            && !wal.is_empty()
        {
            if wal.len() == 1 {
                let (key, (index, primary_term, mut records)) =
                    wal.into_iter().next().expect("single wal entry");
                if !records.is_empty() {
                    let expected_id = wal_instances.get(&key).copied();
                    let shard = self
                        .indices
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&index)
                        .and_then(|units| units.iter().find(|s| s.key == key))
                        .cloned();
                    match shard {
                        Some(shard)
                            if expected_id.is_none_or(|id| shard.instance_id == id)
                                && !shard.is_detached() =>
                        {
                            let _wal_guard =
                                shard.wal_gate.read().unwrap_or_else(|e| e.into_inner());
                            if shard.is_detached() {
                                wal_errors.insert(key, instance_err(&index, key.shard));
                            } else {
                                let async_durability = shard.translog_async.load(Ordering::Relaxed);
                                let epoch = shard.persistence_epoch();
                                records.sort_unstable_by_key(|entry| entry.seq_no);
                                let appended = if async_durability {
                                    p.on_wal_records_batch_async(
                                        &index,
                                        key,
                                        epoch,
                                        primary_term,
                                        records,
                                    )
                                } else {
                                    p.on_wal_records_batch(
                                        &index,
                                        key,
                                        epoch,
                                        primary_term,
                                        records,
                                    )
                                };
                                drop(_wal_guard);
                                if let Err(err) = appended {
                                    failed_instances.insert(key, shard.instance_id);
                                    wal_errors.insert(key, err);
                                }
                                self.drain_async_wal_errors(p.as_ref());
                            }
                        }
                        _ => {
                            wal_errors.insert(key, instance_err(&index, key.shard));
                        }
                    }
                }
            } else {
                let mut durable = Vec::with_capacity(wal.len());
                let mut async_batches = Vec::new();
                let mut held_shards = Vec::with_capacity(wal.len());
                let mut batch_instances = HashMap::with_capacity(wal.len());
                // Read and validate live shard instances under one short lock; never hold
                // `indices` during I/O.
                {
                    let indices = self.indices.read().unwrap_or_else(|e| e.into_inner());
                    for (key, (index, primary_term, records)) in wal {
                        if records.is_empty() {
                            continue;
                        }
                        let expected_id = wal_instances.get(&key).copied();
                        let Some(shard) = indices
                            .get(&index)
                            .and_then(|units| units.iter().find(|s| s.key == key))
                            .cloned()
                            .filter(|s| {
                                expected_id.is_none_or(|id| s.instance_id == id) && !s.is_detached()
                            })
                        else {
                            wal_errors.insert(key, instance_err(&index, key.shard));
                            continue;
                        };
                        let async_durability = shard.translog_async.load(Ordering::Relaxed);
                        let target = ShardWalBatch {
                            index,
                            key,
                            expected_epoch: shard.persistence_epoch(),
                            primary_term,
                            records,
                        };
                        batch_instances.insert(key, shard.instance_id);
                        held_shards.push(shard);
                        if async_durability {
                            async_batches.push(target);
                        } else {
                            durable.push(target);
                        }
                    }
                }
                let mut guards = Vec::with_capacity(held_shards.len());
                let mut detached_keys = BTreeSet::new();
                for shard in &held_shards {
                    let guard = shard.wal_gate.read().unwrap_or_else(|e| e.into_inner());
                    if shard.is_detached() {
                        detached_keys.insert(shard.key);
                        wal_errors.insert(shard.key, instance_err(&shard.name, shard.key.shard));
                    } else {
                        guards.push(guard);
                    }
                }
                async_batches.retain(|b| !detached_keys.contains(&b.key));
                durable.retain(|b| !detached_keys.contains(&b.key));
                for mut b in async_batches {
                    b.records.sort_unstable_by_key(|entry| entry.seq_no);
                    if let Err(err) = p.on_wal_records_batch_async(
                        &b.index,
                        b.key,
                        b.expected_epoch,
                        b.primary_term,
                        b.records,
                    ) {
                        if let Some(&id) = batch_instances.get(&b.key) {
                            failed_instances.insert(b.key, id);
                        }
                        wal_errors.insert(b.key, err);
                    }
                }
                for b in &mut durable {
                    b.records.sort_unstable_by_key(|entry| entry.seq_no);
                }
                if durable.len() == 1 {
                    let b = durable.pop().expect("single durable batch");
                    if let Err(err) = p.on_wal_records_batch(
                        &b.index,
                        b.key,
                        b.expected_epoch,
                        b.primary_term,
                        b.records,
                    ) {
                        if let Some(&id) = batch_instances.get(&b.key) {
                            failed_instances.insert(b.key, id);
                        }
                        wal_errors.insert(b.key, err);
                    }
                } else if durable.len() > 1 {
                    for (key, err) in p.on_wal_records_batches(durable) {
                        if let Some(&id) = batch_instances.get(&key) {
                            failed_instances.insert(key, id);
                        }
                        wal_errors.insert(key, err);
                    }
                }
                drop(guards);
                self.drain_async_wal_errors(p.as_ref());
            }
        }
        if !failed_instances.is_empty() {
            for (key, failed_instance_id) in &failed_instances {
                if let Ok(shard) = self.shard_by_key(*key)
                    && shard.instance_id == *failed_instance_id
                    && let Some((_, list)) = batch.ops.get(key)
                {
                    let bad: hashbrown::HashSet<u64> = list.iter().map(|op| op.seq_no).collect();
                    shard
                        .repl
                        .lock_retained()
                        .remove_seqs(&|seq| bad.contains(&seq));
                }
            }
        }
        let acks = self.replicate_batch_excluding(batch, &wal_errors, &failed_instances);
        Ok(FlushOutcome { acks, wal_errors })
    }

    /// Generates an auto-generated document ID for the given index (or a UUID fallback if the
    /// index does not exist yet).
    pub fn next_auto_id(&self, index: Option<&str>) -> String {
        if let Some(name) = index
            && let Ok(shard) = self.shard(name)
        {
            return DocumentId::auto_generated(shard.pool.next_auto_id()).to_string();
        }
        fresh_uuid().to_hyphenated_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hard_pressure_flushes_sub_bucket_small_pools_and_proceeds_when_empty() {
        let engine = SingleNodeEngine::new().expect("engine");
        for i in 0..4 {
            let idx = format!("tiny-{i}");
            engine
                .create_index(&idx, br#"{"settings":{"refresh_interval":"-1"}}"#)
                .expect("create");
            engine
                .index_doc(&idx, Some("1"), br#"{"m":"x"}"#, &WriteOptions::default())
                .expect("index");
        }
        assert!(engine.write_budget.buffered() > 0);
        assert_eq!(engine.write_budget.largest_active_pool_ids(16).len(), 4);

        let limit = 1024 * 1024 * 1024u64;
        engine.set_test_pressure_override(Some((
            quorix_common::MemoryPressureLevel::Hard,
            limit * 9 / 10,
            limit,
        )));

        // Without refresh, two pressure steps of max_flushes=2 must flush all four tiny pools.
        let _ = engine.check_bulk_memory_pressure_once(2);
        let _ = engine.check_bulk_memory_pressure_once(2);
        let remaining_active: usize = (0..4)
            .map(|i| {
                let idx = format!("tiny-{i}");
                engine
                    .shard(&idx)
                    .expect("shard")
                    .pool
                    .active_buffered_bytes()
            })
            .sum();
        assert_eq!(
            remaining_active, 0,
            "all four small pools must be flushed without refresh under Hard pressure"
        );

        // Safety net: with no flushable candidates and no flush in flight, requests proceed.
        assert!(matches!(
            engine.check_bulk_memory_pressure_once(2),
            MemoryPressureAction::Proceed
        ));
    }

    #[test]
    fn pressure_flush_holds_node_permit_and_never_exceeds_limit() {
        use std::sync::Condvar;

        let engine = Arc::new(SingleNodeEngine::new().expect("engine"));
        let max_flushes = engine.write_budget.max_concurrent_flushes();
        let total_indices = max_flushes + 2;
        for i in 0..total_indices {
            let idx = format!("slow-{i}");
            engine
                .create_index(&idx, br#"{"settings":{"refresh_interval":"-1"}}"#)
                .expect("create");
            engine
                .index_doc(&idx, Some("1"), br#"{"m":"x"}"#, &WriteOptions::default())
                .expect("index");
        }
        let limit = 1024 * 1024 * 1024u64;
        engine.set_test_pressure_override(Some((
            quorix_common::MemoryPressureLevel::Hard,
            limit * 9 / 10,
            limit,
        )));

        let gate = Arc::new((Mutex::new((0usize, 0usize, false)), Condvar::new()));
        let gate_hook = Arc::clone(&gate);
        let eng_hook = Arc::downgrade(&engine);
        *engine
            .test_before_pressure_flush
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(Arc::new(move || {
            let observed = eng_hook
                .upgrade()
                .map_or(0, |e| e.write_budget.in_flight_flushes());
            let (lock, cv) = &*gate_hook;
            let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
            st.0 += 1;
            st.1 = st.1.max(observed);
            cv.notify_all();
            while !st.2 {
                st = cv.wait(st).unwrap_or_else(|p| p.into_inner());
            }
        }));

        std::thread::scope(|s| {
            let mut held_handles = Vec::new();
            for _ in 0..max_flushes {
                let eng = Arc::clone(&engine);
                held_handles.push(s.spawn(move || eng.check_bulk_memory_pressure_once(1)));
            }
            {
                let (lock, cv) = &*gate;
                let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
                while st.0 < max_flushes {
                    st = cv.wait(st).unwrap_or_else(|p| p.into_inner());
                }
                assert_eq!(st.0, max_flushes);
                assert!(
                    st.1 <= max_flushes,
                    "peak in-flight flushes ({}) exceeded max ({max_flushes})",
                    st.1
                );
            }
            // While all node permits are held by slow flushes, extra pressure requests must wait
            // immediately without starting any additional flush.
            for _ in 0..2 {
                let action = engine.check_bulk_memory_pressure_once(1);
                assert!(
                    matches!(action, MemoryPressureAction::WaitHard { .. }),
                    "extra request must wait when no flush permit is free"
                );
            }
            assert_eq!(engine.write_budget.in_flight_flushes(), max_flushes);
            {
                let (lock, cv) = &*gate;
                let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
                assert_eq!(
                    st.0, max_flushes,
                    "no extra flush may enter while permits are full"
                );
                st.2 = true;
                cv.notify_all();
            }
            for h in held_handles {
                let _ = h.join().expect("join");
            }
        });
        assert_eq!(engine.write_budget.in_flight_flushes(), 0);
        *engine
            .test_before_pressure_flush
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = None;
    }

    #[test]
    fn primary_bulk_wal_error_skips_replication_and_fails_shard() {
        let persistence = Arc::new(FailBulkWalPersistence {
            fail_wal: AtomicBool::new(true),
            flushed_segments: AtomicUsize::new(0),
        });
        let hook = Arc::new(FailSpyHook {
            replicated: Mutex::new(Vec::new()),
            failed_primaries: Mutex::new(Vec::new()),
        });
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "wal-fail-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            2 * 1024 * 1024,
            Some(Arc::clone(&persistence) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        engine
            .set_replication_hook(Arc::clone(&hook) as Arc<dyn ReplicationHook>)
            .expect("hook");
        let uuid = engine
            .create_index(
                "wal_fail",
                br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("index")
            .uuid;
        let key = ShardKey::whole(uuid);

        let mut batch = WriteBatch::default();
        engine
            .index_doc_canonical_by_name_with_wal_batch(
                "wal_fail",
                Some("doc1"),
                br#"{"n":1}"#,
                &WriteOptions::default(),
                Some(&mut batch),
            )
            .expect("queued in DWPT");
        let flushed = engine.flush_wal_batch(batch).expect("flush outcome");
        assert!(flushed.wal_errors.contains_key(&key), "WAL error returned");
        assert!(!flushed.acks.contains_key(&key), "no ack for failed unit");
        assert!(
            hook.replicated
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "failed WAL unit must not be replicated"
        );
        assert_eq!(
            *hook
                .failed_primaries
                .lock()
                .unwrap_or_else(|p| p.into_inner()),
            vec![key],
            "cluster hook must be notified to fail the primary shard"
        );

        let shard = engine.shard_by_key(key).expect("shard");
        assert!(shard.is_wal_failed());
        assert!(shard.merges_stopped.load(Ordering::Acquire));

        // Poisoned DWPT must never be written to, refreshed, flushed, or served to peers.
        assert!(
            engine
                .index_doc(
                    "wal_fail",
                    Some("doc2"),
                    br#"{"n":2}"#,
                    &WriteOptions::default(),
                )
                .is_err()
        );
        let refused = engine.refresh_index("wal_fail").expect_err("refused");
        assert!(
            refused.to_string().contains("injected WAL append failure"),
            "the refusal names the cause: {refused}"
        );
        assert!(engine.flush_index("wal_fail").is_err());
        assert!(engine.ops_above_of(key, -1).is_err());
        assert_eq!(
            persistence.flushed_segments.load(Ordering::Acquire),
            0,
            "poisoned DWPT must never flush a segment"
        );

        // A concurrent bulk on the same already-failed shard whose own WAL append succeeds must
        // receive an explicit error ack instead of being silently dropped and acknowledged.
        persistence.fail_wal.store(false, Ordering::Release);
        let mut second = WriteBatch::default();
        let shard = engine.shard_by_key(key).expect("shard");
        second.ops.insert(
            key,
            (
                "wal_fail".to_owned(),
                vec![ReplicatedOp::no_op(99, shard.repl.term())],
            ),
        );
        let second_flushed = engine.flush_wal_batch(second).expect("second flush");
        assert!(
            matches!(second_flushed.acks.get(&key), Some(Err(_))),
            "good-WAL bulk on wal_failed shard must get an explicit error ack, got {:?}",
            second_flushed.acks.get(&key)
        );
    }

    #[test]
    fn single_copy_wal_error_reopens_from_durable_state_and_accepts_writes() {
        let persistence = Arc::new(ReopenOnceWalPersistence {
            fail_wal: AtomicBool::new(true),
            reopens: AtomicUsize::new(0),
            index_name: "reopen_idx".to_owned(),
        });
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "wal-reopen-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            2 * 1024 * 1024,
            Some(Arc::clone(&persistence) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        let uuid = engine
            .create_index(
                "reopen_idx",
                br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("index")
            .uuid;
        let key = ShardKey::whole(uuid);

        let mut batch = WriteBatch::default();
        engine
            .index_doc_canonical_by_name_with_wal_batch(
                "reopen_idx",
                Some("unconfirmed"),
                br#"{"n":1}"#,
                &WriteOptions::default(),
                Some(&mut batch),
            )
            .expect("queued");
        let flushed = engine.flush_wal_batch(batch).expect("flush");
        assert!(flushed.wal_errors.contains_key(&key));

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if persistence.reopens.load(Ordering::Acquire) > 0
                && !engine.shard_by_key(key).expect("shard").is_wal_failed()
            {
                break;
            }
            assert!(Instant::now() < deadline, "shard did not reopen in time");
            std::thread::yield_now();
        }

        // Unconfirmed doc must not be visible after reopen, and new writes must succeed.
        engine.refresh_index("reopen_idx").expect("refresh");
        assert!(
            engine
                .get_doc("reopen_idx", "unconfirmed", true, false)
                .expect("get")
                .is_none(),
            "unconfirmed doc must not be visible after reopen"
        );
        engine
            .index_doc(
                "reopen_idx",
                Some("confirmed"),
                br#"{"n":2}"#,
                &WriteOptions::default(),
            )
            .expect("writes resume after reopen");
        engine.refresh_index("reopen_idx").expect("refresh 2");
        assert!(
            engine
                .get_doc("reopen_idx", "confirmed", true, false)
                .expect("get 2")
                .is_some()
        );
    }

    #[test]
    fn atomic_shard_reopen_never_exposes_unreplayed_shard() {
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "atomic-reopen",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine =
            SingleNodeEngine::with_store_and_persistence(store, pools, 2 * 1024 * 1024, None)
                .expect("engine");
        let uuid = engine
            .create_index(
                "atomic",
                br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("index")
            .uuid;
        let key = ShardKey::whole(uuid);

        engine
            .index_doc(
                "atomic",
                Some("old"),
                br#"{"n":1}"#,
                &WriteOptions::default(),
            )
            .expect("old");
        engine.refresh_index("atomic").expect("refresh old");
        let old_shard = engine.shard_by_key(key).expect("old shard");

        // Barrier pauses the reopen thread AFTER building the new shard and BEFORE WAL replay
        // completes; concurrent writes/searches must still see only the registered shard and
        // never an empty/unreplayed instance.
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let wal_op = ReplicatedOp {
            seq_no: 5,
            primary_term: 1,
            version: 1,
            id: "wal-only".to_owned(),
            kind: OpKind::Index {
                source: Bytes::from_static(br#"{"n":5}"#),
                routing: None,
            },
        };
        let rec = RecoveredIndexData {
            name: "atomic".to_owned(),
            uuid,
            shard: 0,
            shard_dir: std::path::PathBuf::new(),
            segment_paths: Vec::new(),
            live_docs: BTreeMap::new(),
            committed_max_seq_no: 4,
            primary_term: 1,
            global_checkpoint: None,
            wal_records: vec![wal_op],
        };

        let eng_bg = Arc::clone(&engine);
        let old_bg = Arc::clone(&old_shard);
        let entered_bg = Arc::clone(&entered);
        let release_bg = Arc::clone(&release);
        let handle = std::thread::spawn(move || {
            let new_shard = eng_bg
                .build_restored_unit_from_storage(
                    "atomic",
                    key,
                    Vec::new(),
                    BTreeMap::new(),
                    |_| unreachable!("no segments"),
                )
                .expect("build");
            entered_bg.wait();
            release_bg.wait();
            eng_bg
                .finish_shard_recovery(
                    &new_shard,
                    rec.committed_max_seq_no,
                    rec.primary_term,
                    rec.global_checkpoint,
                    rec.wal_records,
                    true,
                )
                .expect("finish recovery");
            let mut indices = eng_bg.indices.write().unwrap_or_else(|p| p.into_inner());
            let units = indices.entry("atomic".to_owned()).or_default();
            assert!(
                units.iter().any(|u| Arc::ptr_eq(u, &old_bg)),
                "old shard must stay registered until swap"
            );
            units.retain(|u| u.key.shard != key.shard);
            units.push(new_shard);
            units.sort_by_key(|s| s.key.shard);
            drop(indices);
            old_bg.detach();
        });

        entered.wait();
        // Between open and end of replay, the old shard still serves search and writes.
        assert_eq!(count_hits(&engine, "atomic", r#"{"match_all":{}}"#), 1);
        assert!(
            engine
                .get_doc("atomic", "wal-only", true, false)
                .expect("get")
                .is_none()
        );
        release.wait();
        handle.join().expect("join");

        // Immediately after the atomic swap, `wal-only` is visible and new writes get seq > 5.
        assert!(
            engine
                .get_doc("atomic", "wal-only", true, false)
                .expect("get wal-only")
                .is_some()
        );
        let after = engine
            .index_doc(
                "atomic",
                Some("after"),
                br#"{"n":6}"#,
                &WriteOptions::default(),
            )
            .expect("write after");
        assert!(
            after.seq_no > 5,
            "expected seq_no > 5, got {}",
            after.seq_no
        );
    }

    #[test]
    fn overtaken_gap_fill_refuses_stale_term() {
        let engine = SingleNodeEngine::new().expect("engine");
        let uuid = engine
            .create_index(
                "overtaken",
                br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("index")
            .uuid;
        let key = ShardKey::whole(uuid);

        engine
            .apply_replicated_ops(
                &uuid,
                7,
                vec![ReplicatedOp {
                    seq_no: 1,
                    primary_term: 7,
                    version: 1,
                    id: "d1".to_owned(),
                    kind: OpKind::Index {
                        source: Bytes::from_static(br#"{"n":1}"#),
                        routing: None,
                    },
                }],
                false,
            )
            .expect("apply seq 1 in term 7");
        // Shard advances to term 8 before the overtaken term-7 promotion runs `fill_gaps`.
        engine.set_primary_term(&uuid, 8).expect("raise term 8");

        let err = engine
            .fill_gaps_through_of(key, 7, 1)
            .expect_err("stale gap fill must be refused");
        assert!(
            matches!(
                err,
                QuorixError::Replication {
                    fault: quorix_common::ReplicationFault::StalePrimaryTerm { known: 8, got: 7 },
                    ..
                }
            ),
            "unexpected error: {err:?}"
        );
        assert_eq!(
            engine.checkpoints_of(key).expect("cp").local,
            -1,
            "hole 0 must remain unfilled after stale gap fill refusal"
        );
    }

    #[test]
    fn finish_reopen_or_continue_handles_second_wal_error() {
        let engine = SingleNodeEngine::new().expect("engine");
        let uuid = engine
            .create_index(
                "reopen_flag",
                br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("index")
            .uuid;
        let key = ShardKey::whole(uuid);
        let shard = engine.shard_by_key(key).expect("shard");

        engine
            .reopening_wal
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key);
        shard.mark_wal_failed(&internal("test"));
        assert!(
            !engine.finish_reopen_or_continue(key),
            "must continue reopening when shard is still wal_failed"
        );
        assert!(
            engine
                .reopening_wal
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .contains(&key)
        );

        shard.wal_failed.store(false, Ordering::Release);
        assert!(
            engine.finish_reopen_or_continue(key),
            "must exit once shard is no longer wal_failed"
        );
        assert!(
            !engine
                .reopening_wal
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .contains(&key)
        );
    }

    struct BatchCountingWalPersistence {
        batch_sizes: Mutex<Vec<usize>>,
    }

    impl NodePersistence for BatchCountingWalPersistence {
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
            records: Vec<WalBatchEntry>,
        ) -> QuorixResult<()> {
            self.batch_sizes
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(records.len());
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
    }

    #[test]
    fn fill_gaps_through_counts_holes_and_writes_in_batches() {
        let persistence = Arc::new(BatchCountingWalPersistence {
            batch_sizes: Mutex::new(Vec::new()),
        });
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "gap-batch-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            2 * 1024 * 1024,
            Some(Arc::clone(&persistence) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        let uuid = engine
            .create_index(
                "gap_batch",
                br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("index")
            .uuid;
        let key = ShardKey::whole(uuid);

        let filled = engine
            .fill_gaps_through_of(key, 1, 4999)
            .expect("fill 5000 holes in batches");
        assert_eq!(filled.len(), 5000);
        assert_eq!(
            *persistence
                .batch_sizes
                .lock()
                .unwrap_or_else(|p| p.into_inner()),
            vec![4096, 904],
            "holes must be written in bounded WAL batches"
        );
        assert_eq!(engine.checkpoints_of(key).expect("cp").local, 4999);
    }

    #[test]
    fn flush_wal_batch_rejects_batch_bound_to_reopened_instance() {
        let persistence = Arc::new(BatchCountingWalPersistence {
            batch_sizes: Mutex::new(Vec::new()),
        });
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "wal-instance-bind",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            2 * 1024 * 1024,
            Some(Arc::clone(&persistence) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        let uuid = engine
            .create_index(
                "inst_bind",
                br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("index")
            .uuid;
        let key = ShardKey::whole(uuid);

        let mut batch = WriteBatch::default();
        engine
            .index_doc_canonical_by_name_with_wal_batch(
                "inst_bind",
                Some("old-doc"),
                br#"{"n":1}"#,
                &WriteOptions::default(),
                Some(&mut batch),
            )
            .expect("queued on old instance");

        // Replace the shard with a brand-new instance before `flush_wal_batch` runs.
        let rec = RecoveredIndexData {
            name: "inst_bind".to_owned(),
            uuid,
            shard: 0,
            shard_dir: std::path::PathBuf::new(),
            segment_paths: Vec::new(),
            live_docs: BTreeMap::new(),
            committed_max_seq_no: -1,
            primary_term: 1,
            global_checkpoint: None,
            wal_records: Vec::new(),
        };
        engine
            .replace_recovered_shard(rec, |_| unreachable!("no segments"), true, None)
            .expect("replace");

        let flushed = engine.flush_wal_batch(batch).expect("flush outcome");
        assert!(
            flushed.wal_errors.contains_key(&key),
            "batch bound to old instance must fail WAL flush"
        );
        assert!(
            persistence
                .batch_sizes
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "old instance batch must never append into replacement shard WAL"
        );
        assert!(
            !engine
                .shard_by_key(key)
                .expect("replacement")
                .is_wal_failed(),
            "stale-instance rejection must never mark the replacement shard wal_failed"
        );
    }
}
