use super::*;

/// The segment readers searchers see, swapped atomically on every publication. It doubles as the
/// shard's [`PublishedIdLookup`]: the version map resolves ids it no longer tracks against the
/// Maximum number of flushed-but-unpublished segments kept in `PublishedReaders::flushed` per shard.
/// Segments beyond this bound stay tracked in `LiveVersionMap` until refresh or merge frees room.
pub(crate) const MAX_FLUSHED_UNPUBLISHED_SEGMENTS: usize = 64;

/// Ceiling for the node-wide budget shared by all shards' `PublishedReaders::flushed` readers
/// and summary Bloom filters (`128 MiB`, further bounded to 1/8 of the `fielddata` breaker).
pub(crate) const MAX_FLUSHED_UNPUBLISHED_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum document count covered by a shard's shared flushed summary Bloom filter (`4 MiB` at
/// 10 bits/key). Above this cap the summary filter turns off until `flushed` empties.
pub(super) const MAX_SUMMARY_BLOOM_DOCS: usize = (quorix_index::AtomicSummaryBloom::MAX_BLOCKS
    * quorix_index::BLOOM_BLOCK_BITS)
    / quorix_index::AtomicSummaryBloom::BITS_PER_KEY;

/// Maximum number of refused unregistered merge candidate keys retained per shard.
pub(super) const MAX_REFUSED_UNREGISTERED_CACHE: usize = 256;

/// Conservative heap metadata estimate for a non-flushed, file-backed segment in a mixed merge.
pub(super) const NON_FLUSHED_FILE_META_ESTIMATE_BYTES: u64 = 16 * 1024;

/// Fixed reader overhead added to raw bundle size when estimating non-flushed in-memory segments.
pub(super) const NON_FLUSHED_HEAP_OVERHEAD_BYTES: u64 = 4 * 1024;

/// Single shared deadline across optimistic rounds and the final locked read in `read_locked`.
pub(super) const READ_REALTIME_DEADLINE: Duration = Duration::from_secs(30);

#[derive(Default)]
pub(super) struct FlushedBudgetState {
    pub(super) reserved_bytes: u64,
    pub(super) max_bytes: u64,
    pub(super) breakers: Option<CircuitBreakerRegistry>,
    pub(super) reservation: Option<quorix_common::MemoryReservation>,
}

/// Node-wide memory budget shared by all shards' `PublishedReaders::flushed` readers and summary
/// Bloom filters, reserved against `BreakerKind::Fielddata` without invoking cache reclaimers.
pub(crate) struct FlushedReadersBudget {
    pub(super) state: Mutex<FlushedBudgetState>,
    /// Bumped whenever bytes are released or the budget ceiling changes, invalidating cached
    /// refused unregistered merge candidates.
    pub(super) release_gen: AtomicU64,
}

impl std::fmt::Debug for FlushedReadersBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        f.debug_struct("FlushedReadersBudget")
            .field("reserved_bytes", &st.reserved_bytes)
            .field("max_bytes", &st.max_bytes)
            .finish()
    }
}

impl FlushedReadersBudget {
    fn cap_for_breakers(breakers: &CircuitBreakerRegistry) -> u64 {
        (breakers.limit_bytes(quorix_common::BreakerKind::Fielddata) / 8)
            .min(MAX_FLUSHED_UNPUBLISHED_BYTES)
    }

    pub(crate) fn for_breakers(breakers: &CircuitBreakerRegistry) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(FlushedBudgetState {
                reserved_bytes: 0,
                max_bytes: Self::cap_for_breakers(breakers),
                breakers: Some(breakers.clone()),
                reservation: None,
            }),
            release_gen: AtomicU64::new(0),
        })
    }

    pub(crate) fn release_gen(&self) -> u64 {
        self.release_gen.load(Ordering::Acquire)
    }

    fn can_fit(&self, bytes: u64) -> bool {
        if bytes == 0 {
            return true;
        }
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.reserved_bytes
            .checked_add(bytes)
            .is_some_and(|next| next <= st.max_bytes)
    }

    pub(crate) fn bind_breakers(&self, breakers: CircuitBreakerRegistry) -> QuorixResult<()> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st
            .breakers
            .as_ref()
            .is_some_and(|cur| cur.same_registry(&breakers))
        {
            return Ok(());
        }
        let held = st.reserved_bytes;
        // Reserve on the new registry before releasing the old reservation so a refusal leaves
        // the prior reservation and ceiling completely intact.
        let next_reservation = if held > 0 {
            Some(breakers.try_reserve_no_reclaim(quorix_common::BreakerKind::Fielddata, held)?)
        } else {
            None
        };
        st.max_bytes = Self::cap_for_breakers(&breakers);
        st.reservation = next_reservation;
        st.breakers = Some(breakers);
        self.release_gen.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn try_reserve(&self, bytes: u64) -> bool {
        if bytes == 0 {
            return true;
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let Some(next) = st.reserved_bytes.checked_add(bytes) else {
            return false;
        };
        if next > st.max_bytes {
            return false;
        }
        if let Some(ref mut res) = st.reservation {
            if res.try_grow_no_reclaim(bytes).is_err() {
                return false;
            }
        } else if let Some(ref reg) = st.breakers {
            match reg.try_reserve_no_reclaim(quorix_common::BreakerKind::Fielddata, bytes) {
                Ok(res) => st.reservation = Some(res),
                Err(_) => return false,
            }
        }
        st.reserved_bytes = next;
        true
    }

    fn release(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let actual = bytes.min(st.reserved_bytes);
        st.reserved_bytes -= actual;
        if let Some(ref mut res) = st.reservation {
            res.shrink(actual);
        }
        if actual > 0 {
            self.release_gen.fetch_add(1, Ordering::Release);
        }
    }

    #[cfg(test)]
    pub(crate) fn reserved_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .reserved_bytes
    }

    #[cfg(test)]
    pub(crate) fn set_max_bytes_for_test(&self, max_bytes: u64) {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .max_bytes = max_bytes;
        self.release_gen.fetch_add(1, Ordering::Release);
    }
}

pub(super) fn visit_segment_id_hashes(
    reader: &QsegSegmentReader,
    sec: &SecurityContext,
    visit: &mut dyn FnMut(u64),
) -> QuorixResult<()> {
    let privilege = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
        "quorix-http engine flushed summary bloom",
    );
    let Some(id_index) = reader.try_id_primary_index(sec)? else {
        if reader.doc_count_internal(&privilege) > 0 {
            return Err(internal(format!(
                "segment [{}] missing _id primary index",
                reader.segment_ulid()
            )));
        }
        return Ok(());
    };
    for item in id_index.iter() {
        let (id, _) = item.map_err(|err| {
            internal(format!(
                "_id index read failed for [{}]: {err}",
                reader.segment_ulid()
            ))
        })?;
        visit(quorix_index::hash_doc_id(id));
    }
    Ok(())
}

/// RAII reservation held between [`PublishedReaders::try_reserve_replace`] and
/// [`PublishedReaders::commit_replace_flushed`]. Releases any extra bytes automatically on drop.
pub(crate) struct PendingFlushedReserve<'a> {
    pub(super) budget: &'a FlushedReadersBudget,
    pub(super) extra_bytes: u64,
    pub(super) armed: bool,
}

impl Drop for PendingFlushedReserve<'_> {
    fn drop(&mut self) {
        if self.armed && self.extra_bytes > 0 {
            self.budget.release(self.extra_bytes);
        }
    }
}

/// `_id` tables of exactly these segments.
#[derive(Debug)]
pub(crate) struct PublishedReaders {
    pub(super) readers: quorix_index::arc_swap::ArcSwap<Vec<Arc<QsegSegmentReader>>>,
    /// Flushed segments not yet promoted to `readers` (invisible to searches, visible to version
    /// lookups and realtime `GET`) so `LiveVersionMap` can retire entries right after flush
    /// instead of buffering them until the next `refresh_interval`.
    pub(super) flushed: quorix_index::arc_swap::ArcSwap<Vec<Arc<QsegSegmentReader>>>,
    /// Shared summary Bloom filter covering every `_id` in `flushed` so new explicit `_id` writes
    /// skip per-segment Bloom probes on a miss.
    pub(super) flushed_bloom:
        quorix_index::arc_swap::ArcSwap<Option<Arc<quorix_index::AtomicSummaryBloom>>>,
    pub(super) flushed_bloom_docs: std::sync::atomic::AtomicUsize,
    pub(super) flushed_bloom_bytes: AtomicU64,
    pub(super) flushed_bloom_disabled: std::sync::atomic::AtomicBool,
    pub(super) flushed_bytes: AtomicU64,
    /// Exact reserved byte count per segment ULID currently in `flushed` (guarded by `config_lock`).
    pub(super) flushed_entry_bytes: Mutex<HashMap<SegmentUlid, u64>>,
    pub(super) flushed_rejected: AtomicU64,
    pub(super) max_flushed_segments: std::sync::atomic::AtomicUsize,
    pub(super) budget: Arc<FlushedReadersBudget>,
    /// `scaling_factor` per `scaled_float` field of the index mapping, applied to every reader
    /// published here so their doc-values columns decode to the mapped doubles.
    pub(super) scaled_fields: quorix_index::arc_swap::ArcSwap<BTreeMap<String, f64>>,
    /// `alias path -> target path` of the mapping's `alias` fields, applied to every reader
    /// published here.
    pub(super) field_aliases: quorix_index::arc_swap::ArcSwap<BTreeMap<String, String>>,
    /// Explicit `format` per `date` field of the mapping, applied to every reader published here.
    pub(super) date_formats: quorix_index::arc_swap::ArcSwap<BTreeMap<String, String>>,
    /// Normalizer filter list per normalized `keyword` field, applied to every reader published
    /// here.
    pub(super) keyword_normalizers: quorix_index::arc_swap::ArcSwap<BTreeMap<String, String>>,
    /// Value per `constant_keyword` field, applied to every reader published here.
    pub(super) constant_keywords: quorix_index::arc_swap::ArcSwap<BTreeMap<String, String>>,
    /// `random_score` salt of the shard, applied to every reader published here.
    pub(super) random_score_salt: std::sync::atomic::AtomicI32,
    /// Circuit breakers of the engine, applied to every reader published here.
    pub(super) breakers: quorix_index::arc_swap::ArcSwap<Option<CircuitBreakerRegistry>>,
    /// Per-engine `QTD2` chunk and term-metadata caches, applied to every reader published here.
    pub(super) term_dict_caches:
        quorix_index::arc_swap::ArcSwap<Option<Arc<quorix_index::TermDictCaches>>>,
    /// Opaque handle to the engine's per-node segment filter bitset cache.
    pub(super) filter_cache_slot:
        quorix_index::arc_swap::ArcSwap<Option<Arc<dyn std::any::Any + Send + Sync>>>,
    /// Weak handle to the engine's request cache so dropped segment readers evict stale answers.
    pub(super) request_cache:
        quorix_index::arc_swap::ArcSwap<Option<std::sync::Weak<RwLock<RequestCache>>>>,
    /// Number of this open index, applied to every reader published here.
    pub(super) index_token: u64,
    /// Serializes writer-side config updates and `publish` so unchanged readers carrying
    /// `index_token` never miss a concurrent setting update. Read paths stay lock-free.
    pub(super) config_lock: Mutex<()>,
}

impl Drop for PublishedReaders {
    fn drop(&mut self) {
        let reader_bytes = self.flushed_bytes.swap(0, Ordering::Relaxed);
        let bloom_bytes = self.flushed_bloom_bytes.swap(0, Ordering::Relaxed);
        self.budget
            .release(reader_bytes.saturating_add(bloom_bytes));
    }
}

impl PublishedReaders {
    pub(super) fn new(budget: Arc<FlushedReadersBudget>) -> Self {
        static NEXT_TOKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            index_token: NEXT_TOKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            config_lock: Mutex::new(()),
            readers: quorix_index::arc_swap::ArcSwap::from_pointee(Vec::new()),
            flushed: quorix_index::arc_swap::ArcSwap::from_pointee(Vec::new()),
            flushed_bloom: quorix_index::arc_swap::ArcSwap::from_pointee(None),
            flushed_bloom_docs: std::sync::atomic::AtomicUsize::new(0),
            flushed_bloom_bytes: AtomicU64::new(0),
            flushed_bloom_disabled: std::sync::atomic::AtomicBool::new(false),
            flushed_bytes: AtomicU64::new(0),
            flushed_entry_bytes: Mutex::new(HashMap::new()),
            flushed_rejected: AtomicU64::new(0),
            max_flushed_segments: std::sync::atomic::AtomicUsize::new(
                MAX_FLUSHED_UNPUBLISHED_SEGMENTS,
            ),
            budget,
            scaled_fields: quorix_index::arc_swap::ArcSwap::from_pointee(BTreeMap::new()),
            field_aliases: quorix_index::arc_swap::ArcSwap::from_pointee(BTreeMap::new()),
            date_formats: quorix_index::arc_swap::ArcSwap::from_pointee(BTreeMap::new()),
            keyword_normalizers: quorix_index::arc_swap::ArcSwap::from_pointee(BTreeMap::new()),
            constant_keywords: quorix_index::arc_swap::ArcSwap::from_pointee(BTreeMap::new()),
            random_score_salt: std::sync::atomic::AtomicI32::new(0),
            breakers: quorix_index::arc_swap::ArcSwap::from_pointee(None),
            term_dict_caches: quorix_index::arc_swap::ArcSwap::from_pointee(None),
            filter_cache_slot: quorix_index::arc_swap::ArcSwap::from_pointee(None),
            request_cache: quorix_index::arc_swap::ArcSwap::from_pointee(None),
        }
    }

    pub(crate) fn set_term_dict_caches(&self, caches: Arc<quorix_index::TermDictCaches>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        self.term_dict_caches.store(Arc::new(Some(caches.clone())));
        for reader in self.readers.load().iter() {
            reader.set_term_dict_caches(caches.clone());
        }
    }

    pub(crate) fn set_filter_cache_slot(&self, slot: Arc<dyn std::any::Any + Send + Sync>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        self.filter_cache_slot.store(Arc::new(Some(slot.clone())));
        for reader in self.readers.load().iter() {
            reader.set_filter_cache_slot(slot.clone());
        }
    }

    pub(crate) fn set_request_cache(&self, cache: std::sync::Weak<RwLock<RequestCache>>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        self.request_cache.store(Arc::new(Some(cache.clone())));
        for reader in self.readers.load().iter() {
            Self::attach_request_cache_hook(reader, &cache);
        }
    }

    fn attach_request_cache_hook(
        reader: &Arc<QsegSegmentReader>,
        cache: &std::sync::Weak<RwLock<RequestCache>>,
    ) {
        let token = cache.as_ptr() as usize;
        if token == 0 {
            return;
        }
        let weak = cache.clone();
        let ulid = reader.segment_ulid();
        reader.register_drop_hook(
            token,
            Box::new(move || {
                if let Some(c) = weak.upgrade()
                    && let Ok(mut guard) = c.write()
                {
                    guard.evict_segment(ulid);
                }
            }),
        );
    }

    pub(crate) fn set_breakers(&self, breakers: CircuitBreakerRegistry) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        self.breakers.store(Arc::new(Some(breakers.clone())));
        for reader in self.readers.load().iter() {
            reader.set_breakers(breakers.clone());
        }
    }

    pub(crate) fn breakers(&self) -> Option<CircuitBreakerRegistry> {
        self.breakers.load().as_ref().clone()
    }

    /// Sets the `random_score` salt (`index name hash << 10 | shard id`) of this shard.
    pub(crate) fn set_random_score_salt(&self, salt: i32) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        self.random_score_salt
            .store(salt, std::sync::atomic::Ordering::Relaxed);
        for reader in self.readers.load().iter() {
            reader.set_random_score_salt(salt);
        }
    }

    /// Replaces the `scaled_float` factors of the mapping and applies them to the published
    /// readers.
    pub(crate) fn set_date_formats(&self, formats: BTreeMap<String, String>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let formats = Arc::new(formats);
        self.date_formats.store(Arc::clone(&formats));
        for reader in self.readers.load().iter() {
            reader.set_date_formats_shared(&formats);
        }
    }

    pub(crate) fn set_keyword_normalizers(&self, normalizers: BTreeMap<String, String>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let normalizers = Arc::new(normalizers);
        self.keyword_normalizers.store(Arc::clone(&normalizers));
        for reader in self.readers.load().iter() {
            reader.set_keyword_normalizers_shared(&normalizers);
        }
    }

    pub(crate) fn keyword_normalizers(&self) -> Arc<BTreeMap<String, String>> {
        self.keyword_normalizers.load_full()
    }

    pub(crate) fn set_constant_keywords(&self, values: BTreeMap<String, String>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let values = Arc::new(values);
        self.constant_keywords.store(Arc::clone(&values));
        for reader in self.readers.load().iter() {
            reader.set_constant_keywords_shared(&values);
        }
    }

    pub(crate) fn set_field_aliases(&self, aliases: BTreeMap<String, String>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let aliases = Arc::new(aliases);
        self.field_aliases.store(Arc::clone(&aliases));
        for reader in self.readers.load().iter() {
            reader.set_field_aliases_shared(&aliases);
        }
    }

    pub(crate) fn set_scaled_fields(&self, factors: BTreeMap<String, f64>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let factors = Arc::new(factors);
        self.scaled_fields.store(Arc::clone(&factors));
        for reader in self.readers.load().iter() {
            reader.set_scaled_fields(&factors);
        }
    }

    /// Returns the currently published readers.
    pub(crate) fn snapshot(&self) -> Arc<Vec<Arc<QsegSegmentReader>>> {
        self.readers.load_full()
    }

    /// Returns the flushed-but-unpublished readers (for realtime `GET` only).
    pub(crate) fn flushed_snapshot(&self) -> Arc<Vec<Arc<QsegSegmentReader>>> {
        self.flushed.load_full()
    }

    /// Returns a flushed-but-unpublished reader for `ulid`, if registered.
    pub(crate) fn flushed_reader(&self, ulid: SegmentUlid) -> Option<Arc<QsegSegmentReader>> {
        self.flushed
            .load()
            .iter()
            .find(|r| r.segment_ulid() == ulid)
            .cloned()
    }

    /// Returns the set of segment ULIDs currently tracked in `flushed`.
    pub(crate) fn flushed_ulids(&self) -> HashSet<SegmentUlid> {
        self.flushed
            .load()
            .iter()
            .map(|r| r.segment_ulid())
            .collect()
    }

    pub(crate) fn budget_release_gen(&self) -> u64 {
        self.budget.release_gen()
    }

    pub(crate) fn budget_can_fit(&self, bytes: u64) -> bool {
        self.budget.can_fit(bytes)
    }

    /// Registers a flushed-but-unpublished segment reader for version lookups and realtime `GET`,
    /// bounded by per-shard count and the node-wide `FlushedReadersBudget` (including summary
    /// Bloom bytes). Returns `false` if already published or if the bound was reached (caller then
    /// keeps the segment's entries in `LiveVersionMap`).
    #[cfg(test)]
    pub(crate) fn add_flushed(&self, reader: Arc<QsegSegmentReader>) -> bool {
        self.add_flushed_with_hashes(reader, None)
    }

    pub(crate) fn add_flushed_with_hashes(
        &self,
        reader: Arc<QsegSegmentReader>,
        precomputed_hashes: Option<&[u64]>,
    ) -> bool {
        self.add_flushed_with_hashes_using(reader, precomputed_hashes, visit_segment_id_hashes)
    }

    fn add_flushed_with_hashes_using(
        &self,
        reader: Arc<QsegSegmentReader>,
        precomputed_hashes: Option<&[u64]>,
        visit_hashes: impl Fn(
            &QsegSegmentReader,
            &SecurityContext,
            &mut dyn FnMut(u64),
        ) -> QuorixResult<()>,
    ) -> bool {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let ulid = reader.segment_ulid();
        if self.readers.load().iter().any(|r| r.segment_ulid() == ulid) {
            return false;
        }
        let cur = self.flushed.load();
        if cur.iter().any(|r| r.segment_ulid() == ulid) {
            return true;
        }
        let max_segments = self.max_flushed_segments.load(Ordering::Relaxed);
        if cur.len() >= max_segments {
            self.flushed_rejected.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let reader_bytes = reader.flushed_tracked_bytes();
        if !self.budget.try_reserve(reader_bytes) {
            self.flushed_rejected.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        // Update `flushed_bloom` before storing `flushed` so any lookup seeing the new segment
        // also observes its hashes (or `None`, which falls back safely to per-segment probes).
        if !self.flushed_bloom_disabled.load(Ordering::Relaxed) {
            let sec = SecurityContext::unrestricted();
            let privilege = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
                "quorix-http engine flushed summary bloom",
            );
            let doc_count = reader.doc_count_internal(&privilege);
            let precomputed = precomputed_hashes.filter(|h| !h.is_empty() || doc_count == 0);
            let new_docs = match precomputed {
                Some(h) => h.len(),
                None => {
                    usize::try_from(reader.live_root_doc_count(&privilege)).unwrap_or(usize::MAX)
                }
            };
            if new_docs > 0 || !cur.is_empty() {
                let cur_docs = self.flushed_bloom_docs.load(Ordering::Relaxed);
                let needed_docs = cur_docs.saturating_add(new_docs);
                let cur_bloom = self.flushed_bloom.load();
                if let Some(bloom) = cur_bloom.as_ref()
                    && needed_docs <= bloom.max_docs()
                {
                    let mut inserted = 0usize;
                    let res = match precomputed {
                        Some(h) => {
                            bloom.insert_hashes(h);
                            inserted = h.len();
                            Ok(())
                        }
                        None => visit_hashes(&reader, &sec, &mut |h| {
                            bloom.insert_hash(h);
                            inserted = inserted.saturating_add(1);
                        }),
                    };
                    match res {
                        Ok(()) => {
                            self.flushed_bloom_docs
                                .store(cur_docs.saturating_add(inserted), Ordering::Relaxed);
                        }
                        Err(err) => {
                            self.disable_flushed_bloom(&format!(
                                "segment {ulid} id hash read failed: {err}"
                            ));
                        }
                    }
                } else if needed_docs <= MAX_SUMMARY_BLOOM_DOCS {
                    let target = needed_docs.max(1);
                    let Some(new_bloom_bytes) =
                        quorix_index::AtomicSummaryBloom::byte_len_for_docs(target)
                    else {
                        self.disable_flushed_bloom(&format!(
                            "segment {ulid} summary bloom exceeds max blocks for {target} docs"
                        ));
                        let mut next = cur.as_ref().clone();
                        next.push(reader);
                        let mut sizes = self
                            .flushed_entry_bytes
                            .lock()
                            .unwrap_or_else(|p| p.into_inner());
                        sizes.insert(ulid, reader_bytes);
                        let total_bytes: u64 = sizes.values().copied().sum();
                        self.flushed_bytes.store(total_bytes, Ordering::Relaxed);
                        self.flushed.store(Arc::new(next));
                        return true;
                    };
                    let new_bloom_u64 = new_bloom_bytes as u64;
                    if !self.budget.try_reserve(new_bloom_u64) {
                        self.disable_flushed_bloom(&format!(
                            "segment {ulid} summary bloom reservation ({new_bloom_u64} B) refused by node budget"
                        ));
                    } else if let Some(next_bloom) =
                        quorix_index::AtomicSummaryBloom::for_docs(target)
                    {
                        let mut rebuild_err: Option<String> = None;
                        for existing in cur.iter() {
                            if let Err(err) =
                                visit_hashes(existing, &sec, &mut |h| next_bloom.insert_hash(h))
                            {
                                rebuild_err = Some(format!(
                                    "existing segment {} id hash read failed during bloom rebuild: {err}",
                                    existing.segment_ulid()
                                ));
                                break;
                            }
                        }
                        let mut inserted = 0usize;
                        if rebuild_err.is_none() {
                            let new_res = match precomputed {
                                Some(h) => {
                                    next_bloom.insert_hashes(h);
                                    inserted = h.len();
                                    Ok(())
                                }
                                None => visit_hashes(&reader, &sec, &mut |h| {
                                    next_bloom.insert_hash(h);
                                    inserted = inserted.saturating_add(1);
                                }),
                            };
                            if let Err(err) = new_res {
                                rebuild_err = Some(format!(
                                    "segment {ulid} id hash read failed during bloom rebuild: {err}"
                                ));
                            }
                        }
                        if let Some(reason) = rebuild_err {
                            drop(next_bloom);
                            self.budget.release(new_bloom_u64);
                            self.disable_flushed_bloom(&reason);
                        } else {
                            let old_bloom_bytes = self
                                .flushed_bloom_bytes
                                .swap(new_bloom_u64, Ordering::Relaxed);
                            self.flushed_bloom
                                .store(Arc::new(Some(Arc::new(next_bloom))));
                            self.flushed_bloom_docs
                                .store(cur_docs.saturating_add(inserted), Ordering::Relaxed);
                            self.budget.release(old_bloom_bytes);
                        }
                    } else {
                        self.budget.release(new_bloom_u64);
                        self.disable_flushed_bloom(&format!(
                            "segment {ulid} summary bloom allocation exceeded bound"
                        ));
                    }
                } else {
                    self.disable_flushed_bloom(&format!(
                        "segment {ulid} doc count {needed_docs} exceeded summary bloom cap"
                    ));
                }
            }
        }
        let mut next = cur.as_ref().clone();
        next.push(reader);
        let mut sizes = self
            .flushed_entry_bytes
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        sizes.insert(ulid, reader_bytes);
        let total_bytes: u64 = sizes.values().copied().sum();
        self.flushed_bytes.store(total_bytes, Ordering::Relaxed);
        self.flushed.store(Arc::new(next));
        true
    }

    fn disable_flushed_bloom(&self, reason: &str) {
        self.flushed_bloom.store(Arc::new(None));
        self.flushed_bloom_docs.store(0, Ordering::Relaxed);
        self.flushed_bloom_disabled.store(true, Ordering::Relaxed);
        let old_bloom_bytes = self.flushed_bloom_bytes.swap(0, Ordering::Relaxed);
        self.budget.release(old_bloom_bytes);
        eprintln!("component=published_readers event=flushed_bloom_disabled reason={reason}");
    }

    fn reset_flushed_bloom_if_empty(&self, remaining: &[Arc<QsegSegmentReader>]) {
        if remaining.is_empty() {
            self.flushed_bloom.store(Arc::new(None));
            self.flushed_bloom_docs.store(0, Ordering::Relaxed);
            self.flushed_bloom_disabled.store(false, Ordering::Relaxed);
            let old_bloom_bytes = self.flushed_bloom_bytes.swap(0, Ordering::Relaxed);
            self.budget.release(old_bloom_bytes);
        }
    }

    #[cfg(test)]
    pub(crate) fn set_flushed_limits_for_test(&self, max_segments: usize, max_bytes: u64) {
        self.max_flushed_segments
            .store(max_segments, Ordering::Relaxed);
        self.budget.set_max_bytes_for_test(max_bytes);
    }

    #[cfg(test)]
    pub(crate) fn flushed_rejected_count(&self) -> u64 {
        self.flushed_rejected.load(Ordering::Relaxed)
    }

    /// Reserves the estimated extra bytes for a mixed unregistered merge BEFORE compaction runs so
    /// a budget refusal skips the merge with zero CPU or disk cost.
    ///
    /// Pure-`flushed` merges (all inputs in `flushed`) and pure-untracked merges (no input in
    /// `flushed`) reserve `0` extra bytes here; exact size is still verified by
    /// [`Self::ensure_reserve_covers`] after the merged reader is opened.
    pub(crate) fn try_reserve_unregistered_estimate(
        &self,
        retired: &[SegmentUlid],
        inputs: &[MergeSegmentInput],
    ) -> Option<PendingFlushedReserve<'_>> {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let cur = self.flushed.load();
        if !cur.iter().any(|r| retired.contains(&r.segment_ulid())) {
            return Some(PendingFlushedReserve {
                budget: &self.budget,
                extra_bytes: 0,
                armed: false,
            });
        }
        let est_extra: u64 = inputs
            .iter()
            .filter(|input| {
                !cur.iter()
                    .any(|r| r.segment_ulid() == input.qseg.segment_ulid())
            })
            .map(|input| {
                if input.qseg.source_path().is_none() {
                    input
                        .qseg
                        .file_len()
                        .saturating_add(NON_FLUSHED_HEAP_OVERHEAD_BYTES)
                } else {
                    NON_FLUSHED_FILE_META_ESTIMATE_BYTES
                }
            })
            .fold(0u64, u64::saturating_add);
        if est_extra > 0 && !self.budget.try_reserve(est_extra) {
            self.flushed_rejected.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        Some(PendingFlushedReserve {
            budget: &self.budget,
            extra_bytes: est_extra,
            armed: est_extra > 0,
        })
    }

    /// Ensures a pre-reserved [`PendingFlushedReserve`] covers the exact tracked size of
    /// `replacement`, growing the reservation for any shortfall or returning `false` on refusal.
    pub(crate) fn ensure_reserve_covers(
        &self,
        retired: &[SegmentUlid],
        replacement: &QsegSegmentReader,
        pending: &mut PendingFlushedReserve<'_>,
    ) -> bool {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let cur = self.flushed.load();
        if !cur.iter().any(|r| retired.contains(&r.segment_ulid())) {
            return true;
        }
        if self
            .readers
            .load()
            .iter()
            .any(|r| r.segment_ulid() == replacement.segment_ulid())
        {
            return true;
        }
        let sizes = self
            .flushed_entry_bytes
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let old_bytes: u64 = cur
            .iter()
            .filter(|r| retired.contains(&r.segment_ulid()))
            .map(|r| {
                sizes
                    .get(&r.segment_ulid())
                    .copied()
                    .unwrap_or_else(|| r.flushed_tracked_bytes())
            })
            .sum();
        drop(sizes);
        let covered = old_bytes.saturating_add(pending.extra_bytes);
        let new_bytes = replacement.flushed_tracked_bytes();
        if new_bytes <= covered {
            return true;
        }
        let shortfall = new_bytes - covered;
        if !self.budget.try_reserve(shortfall) {
            self.flushed_rejected.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        pending.extra_bytes = pending.extra_bytes.saturating_add(shortfall);
        pending.armed = true;
        true
    }

    /// Reserves any extra bytes needed to replace `retired` flushed segments with `replacement`
    /// BEFORE `state.sink.replace_unregistered` mutates the shard. Returns `None` when the node
    /// budget refuses the larger output so the caller skips the merge and keeps every retired
    /// flushed reader intact (never dropping a reader while nothing else answers for its IDs).
    pub(crate) fn try_reserve_replace(
        &self,
        retired: &[SegmentUlid],
        replacement: &QsegSegmentReader,
    ) -> Option<PendingFlushedReserve<'_>> {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let cur = self.flushed.load();
        if !cur.iter().any(|r| retired.contains(&r.segment_ulid())) {
            return Some(PendingFlushedReserve {
                budget: &self.budget,
                extra_bytes: 0,
                armed: false,
            });
        }
        if self
            .readers
            .load()
            .iter()
            .any(|r| r.segment_ulid() == replacement.segment_ulid())
        {
            return Some(PendingFlushedReserve {
                budget: &self.budget,
                extra_bytes: 0,
                armed: false,
            });
        }
        let sizes = self
            .flushed_entry_bytes
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let old_bytes: u64 = cur
            .iter()
            .filter(|r| retired.contains(&r.segment_ulid()))
            .map(|r| {
                sizes
                    .get(&r.segment_ulid())
                    .copied()
                    .unwrap_or_else(|| r.flushed_tracked_bytes())
            })
            .sum();
        drop(sizes);
        let new_bytes = replacement.flushed_tracked_bytes();
        let extra = new_bytes.saturating_sub(old_bytes);
        if extra > 0 && !self.budget.try_reserve(extra) {
            self.flushed_rejected.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        Some(PendingFlushedReserve {
            budget: &self.budget,
            extra_bytes: extra,
            armed: true,
        })
    }

    /// Commits a previously reserved swap of `retired` flushed segments to `replacement` inside
    /// `begin_segment_swap`. Consumes `pending` so its extra reservation transfers into
    /// `flushed_entry_bytes` without ever dropping or resurrecting any document version.
    pub(crate) fn commit_replace_flushed(
        &self,
        retired: &[SegmentUlid],
        replacement: Arc<QsegSegmentReader>,
        mut pending: PendingFlushedReserve<'_>,
    ) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let extra_held = pending.extra_bytes;
        pending.armed = false;
        let cur = self.flushed.load();
        if !cur.iter().any(|r| retired.contains(&r.segment_ulid())) {
            if extra_held > 0 {
                self.budget.release(extra_held);
            }
            return;
        }
        let all_retired_in_flushed = retired
            .iter()
            .all(|u| cur.iter().any(|r| r.segment_ulid() == *u));
        let mut next: Vec<Arc<QsegSegmentReader>> = cur
            .iter()
            .filter(|r| !retired.contains(&r.segment_ulid()))
            .cloned()
            .collect();
        let mut sizes = self
            .flushed_entry_bytes
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut old_bytes = 0u64;
        for r in cur.iter() {
            let ulid = r.segment_ulid();
            if retired.contains(&ulid) {
                old_bytes = old_bytes.saturating_add(
                    sizes
                        .remove(&ulid)
                        .unwrap_or_else(|| r.flushed_tracked_bytes()),
                );
            }
        }
        let rep_ulid = replacement.segment_ulid();
        let already_published = self
            .readers
            .load()
            .iter()
            .any(|r| r.segment_ulid() == rep_ulid);
        if already_published {
            self.budget.release(old_bytes.saturating_add(extra_held));
        } else {
            let new_bytes = replacement.flushed_tracked_bytes();
            let covered = old_bytes.saturating_add(extra_held);
            debug_assert!(
                new_bytes <= covered,
                "reserved flushed bytes ({covered}) must cover replacement ({new_bytes})"
            );
            if covered > new_bytes {
                self.budget.release(covered - new_bytes);
            }
            sizes.insert(rep_ulid, new_bytes);
            next.push(replacement);
            if !all_retired_in_flushed {
                // A retired segment outside `flushed` (e.g. rejected by the bound) may
                // contribute doc IDs missing from `flushed_bloom`. Disable it before storing
                // `next` so lookups fall back to per-segment probes until `flushed` empties.
                self.disable_flushed_bloom("mixed unregistered merge");
            }
        }
        let total_bytes: u64 = sizes.values().copied().sum();
        drop(sizes);
        self.flushed_bytes.store(total_bytes, Ordering::Relaxed);
        self.reset_flushed_bloom_if_empty(&next);
        self.flushed.store(Arc::new(next));
    }

    /// Removes `retired` segments from the flushed-but-unpublished lookup list.
    pub(crate) fn remove_flushed(&self, retired: &[SegmentUlid]) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let cur = self.flushed.load();
        if cur.is_empty() {
            return;
        }
        if !cur.iter().any(|r| retired.contains(&r.segment_ulid())) {
            return;
        }
        let next: Vec<Arc<QsegSegmentReader>> = cur
            .iter()
            .filter(|r| !retired.contains(&r.segment_ulid()))
            .cloned()
            .collect();
        let mut sizes = self
            .flushed_entry_bytes
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut removed_bytes = 0u64;
        for r in cur.iter() {
            let ulid = r.segment_ulid();
            if retired.contains(&ulid) {
                removed_bytes = removed_bytes.saturating_add(
                    sizes
                        .remove(&ulid)
                        .unwrap_or_else(|| r.flushed_tracked_bytes()),
                );
            }
        }
        let total_bytes: u64 = sizes.values().copied().sum();
        drop(sizes);
        self.budget.release(removed_bytes);
        self.flushed_bytes.store(total_bytes, Ordering::Relaxed);
        self.reset_flushed_bloom_if_empty(&next);
        self.flushed.store(Arc::new(next));
    }

    /// Makes `readers` the set searchers and version lookups see.
    ///
    /// Readers already carrying `self.index_token` keep their existing configuration intact.
    pub(crate) fn publish(&self, readers: Vec<Arc<QsegSegmentReader>>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let factors = self.scaled_fields.load();
        let aliases = self.field_aliases.load();
        let formats = self.date_formats.load();
        let normalizers = self.keyword_normalizers.load();
        let constants = self.constant_keywords.load();
        let salt = self
            .random_score_salt
            .load(std::sync::atomic::Ordering::Relaxed);
        let breakers = self.breakers();
        let term_dict_caches = self.term_dict_caches.load();
        let filter_cache_slot = self.filter_cache_slot.load();
        let request_cache = self.request_cache.load();
        for reader in &readers {
            if reader.index_token() == self.index_token {
                continue;
            }
            reader.set_random_score_salt(salt);
            reader.set_scaled_fields(&factors);
            reader.set_field_aliases_shared(&aliases);
            reader.set_date_formats_shared(&formats);
            reader.set_keyword_normalizers_shared(&normalizers);
            reader.set_constant_keywords_shared(&constants);
            if let Some(ref reg) = breakers {
                reader.set_breakers(reg.clone());
            }
            if let Some(ref caches) = **term_dict_caches {
                reader.set_term_dict_caches(caches.clone());
            }
            if let Some(ref slot) = **filter_cache_slot {
                reader.set_filter_cache_slot(slot.clone());
            }
            if let Some(ref req_cache) = **request_cache {
                Self::attach_request_cache_hook(reader, req_cache);
            }
            reader.set_index_token(self.index_token);
        }
        // Publish first, then drop promoted segments from `flushed`, so a concurrent lookup can
        // see a segment in both but never in neither.
        let promoted: HashSet<SegmentUlid> = readers.iter().map(|r| r.segment_ulid()).collect();
        self.readers.store(Arc::new(readers));
        let cur_flushed = self.flushed.load();
        if !cur_flushed.is_empty()
            && cur_flushed
                .iter()
                .any(|r| promoted.contains(&r.segment_ulid()))
        {
            let remaining: Vec<Arc<QsegSegmentReader>> = cur_flushed
                .iter()
                .filter(|r| !promoted.contains(&r.segment_ulid()))
                .cloned()
                .collect();
            let mut sizes = self
                .flushed_entry_bytes
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut removed_bytes = 0u64;
            for r in cur_flushed.iter() {
                let ulid = r.segment_ulid();
                if promoted.contains(&ulid) {
                    removed_bytes = removed_bytes.saturating_add(
                        sizes
                            .remove(&ulid)
                            .unwrap_or_else(|| r.flushed_tracked_bytes()),
                    );
                }
            }
            let total_bytes: u64 = sizes.values().copied().sum();
            drop(sizes);
            self.budget.release(removed_bytes);
            self.flushed_bytes.store(total_bytes, Ordering::Relaxed);
            self.reset_flushed_bloom_if_empty(&remaining);
            self.flushed.store(Arc::new(remaining));
        }
    }
}

impl PublishedIdLookup for PublishedReaders {
    fn lookup(&self, id: &str, hash: u64) -> Option<PublishedVersion> {
        // Load `flushed` before `flushed_bloom` and `readers`, opposite of `add_flushed` and
        // `publish`'s store order, so a concurrent addition or promotion cannot hide a segment.
        let flushed = self.flushed.load();
        let flushed_bloom = self.flushed_bloom.load();
        let readers = self.readers.load();
        let privilege = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
            "quorix-http engine version resolution",
        );
        let probe_flushed = !flushed.is_empty()
            && flushed_bloom
                .as_ref()
                .as_ref()
                .is_none_or(|b| b.might_contain_hash(hash));
        let mut best: Option<PublishedVersion> = None;
        let iter_flushed = probe_flushed
            .then(|| flushed.iter().rev())
            .into_iter()
            .flatten();
        for reader in iter_flushed.chain(readers.iter().rev()) {
            let Some(entry) = reader.lookup_live_id(&privilege, id, hash) else {
                continue;
            };
            let newer = best.is_none_or(|b| {
                (entry.seq_no.as_i64(), entry.version) > (b.seq_no.as_i64(), b.version)
            });
            if newer {
                best = Some(PublishedVersion {
                    seq_no: entry.seq_no,
                    primary_term: entry.primary_term,
                    version: entry.version,
                    segment_ulid: reader.segment_ulid(),
                    doc_id: entry.doc_id,
                });
            }
        }
        best
    }
}

/// Entries of the unrefreshed-document map whose table is kept across a refresh; a map that grew
/// beyond this during a large bulk load is shrunk back so the memory is reusable.
pub(super) const PENDING_RETAINED_CAPACITY: usize = 4_096;

/// Drops `pending` entries whose documents are already flushed to a segment, deleted, or
/// superseded in `vmap`, and shrinks oversized map capacity back to [`PENDING_RETAINED_CAPACITY`].
pub(super) fn prune_pending_and_shrink(state: &mut ShardState, vmap: &LiveVersionMap) {
    state.pending.retain(|id, doc| {
        quorix_common::SeqNo::from_raw(doc.seq_no)
            .ok()
            .is_some_and(|s| vmap.is_unflushed_at(id, s))
    });
    if state.pending.capacity() > PENDING_RETAINED_CAPACITY {
        state.pending.shrink_to(PENDING_RETAINED_CAPACITY);
    }
}

/// Minimum retired version-map entries before asking idle workers to trim freed pages.
pub(super) const RETIRE_TRIM_MIN_ENTRIES: u64 = 50_000;

/// Minimum interval between process-wide epoch trim requests triggered by retirements.
pub(super) const RETIRE_TRIM_MIN_INTERVAL_MS: u64 = 1_000;

pub(super) fn should_request_retire_trim_at(
    dropped: u64,
    now_ms: u64,
    pending: &AtomicU64,
    last_ms: &AtomicU64,
) -> bool {
    if dropped == 0 {
        return false;
    }
    let total = pending
        .fetch_add(dropped, Ordering::Relaxed)
        .saturating_add(dropped);
    if total < RETIRE_TRIM_MIN_ENTRIES {
        return false;
    }
    let prev_ms = last_ms.load(Ordering::Relaxed);
    if prev_ms != 0 && now_ms.saturating_sub(prev_ms) < RETIRE_TRIM_MIN_INTERVAL_MS {
        return false;
    }
    let next_ms = now_ms.max(1);
    if last_ms
        .compare_exchange(prev_ms, next_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
    {
        pending.store(0, Ordering::Relaxed);
        true
    } else {
        false
    }
}

/// Bumps the cooperative allocator-trim epoch at most once per second across all shards after
/// enough entries were retired, so flush/write threads never run `mi_collect(true)` synchronously.
pub(super) fn maybe_request_retire_trim(dropped: usize, pools: &ThreadPoolRegistry) {
    static ANCHOR: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static PENDING: AtomicU64 = AtomicU64::new(0);

    if dropped == 0 {
        return;
    }
    let now_ms =
        u64::try_from(ANCHOR.get_or_init(Instant::now).elapsed().as_millis()).unwrap_or(u64::MAX);
    if should_request_retire_trim_at(dropped as u64, now_ms, &PENDING, &LAST_MS)
        && quorix_common::memory_trim::request_collect().is_some()
    {
        pools.wake_for_trim();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn realtime_get_survives_flush_and_retire_before_unflushed_read() {
        let engine = small_buffer_engine();
        engine
            .index_doc(
                "t",
                Some("seed"),
                br#"{"title":"seed","n":0}"#,
                &WriteOptions::default(),
            )
            .expect("seed");
        let shard = engine.shard("t").expect("shard");
        let ids = vec!["d-live".to_owned(), "d-del".to_owned()];
        bulk_write_docs(&engine, "t", &ids, 1);

        // Simulate flush + attach + retire landing between the first version lookup and
        // `read_unflushed_source`.
        let shard_live = Arc::clone(&shard);
        BEFORE_READ_UNFLUSHED.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move |id| {
                assert_eq!(id, "d-live");
                shard_live.pool.flush_largest().expect("flush");
                false
            }));
        });
        let got = engine
            .get_doc("t", "d-live", true, false)
            .expect("get d-live")
            .expect("flushed-and-retired doc must not return 404");
        assert_eq!(got.id, "d-live");

        // Same race combined with a delete: the tombstone must still return 404.
        let shard_del = Arc::clone(&shard);
        bulk_write_docs(&engine, "t", &["d-del-2".to_owned()], 5);
        BEFORE_READ_UNFLUSHED.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move |id| {
                assert_eq!(id, "d-del-2");
                shard_del.pool.flush_largest().expect("flush");
                // Delete directly through the pool (no ShardState lock), matching a concurrent
                // write landing while `read_locked` holds `ShardState`.
                shard_del
                    .pool
                    .delete_document("d-del-2", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
                    .expect("delete");
                false
            }));
        });
        assert!(
            engine
                .get_doc("t", "d-del-2", true, false)
                .expect("get d-del-2")
                .is_none(),
            "tombstoned doc must still return 404"
        );
    }

    #[test]
    fn failed_refresh_and_merge_never_leave_stale_flushed_reader_or_resurrect_delete() {
        let persistence = CoverageRecorder::new(true);
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "failed-refresh-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            1024 * 1024,
            Some(Arc::clone(&persistence) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        engine
            .create_index("t", br#"{"settings":{"refresh_interval":"-1"}}"#)
            .expect("create");
        engine
            .index_doc(
                "t",
                Some("seed"),
                br#"{"title":"seed","n":0}"#,
                &WriteOptions::default(),
            )
            .expect("seed");
        let ids: Vec<String> = (0..6_000).map(|i| format!("d-{i}")).collect();
        bulk_write_docs(&engine, "t", &ids, 1);
        let shard = engine.shard("t").expect("shard");
        let vmap = shard.pool.live_version_map();
        let flushed = shard.readers.flushed_snapshot();
        assert!(!flushed.is_empty(), "auto-flush must populate flushed");
        let victim = ids
            .iter()
            .find(|id| {
                vmap.get_or_published(id).is_some_and(|e| {
                    e.segment_ulid
                        .is_some_and(|u| flushed.iter().any(|r| r.segment_ulid() == u))
                })
            })
            .expect("flushed victim")
            .clone();
        engine
            .delete_doc("t", &victim, &WriteOptions::default())
            .expect("delete victim");

        // Inject a commit failure during refresh: the tombstone must be put back so
        // `prune_deleted_at` cannot drop it while the old reader stays in `flushed`.
        persistence.fail_flushed.store(true, Ordering::Relaxed);
        assert!(engine.refresh_index("t").is_err());
        let later = vmap.now_ms().saturating_add(1_000);
        assert_eq!(vmap.prune_deleted_at(later, 0), 0);
        assert!(
            engine
                .get_doc("t", &victim, true, false)
                .expect("get after failed refresh")
                .is_none(),
            "deleted victim must not resurrect after failed refresh"
        );

        persistence.fail_flushed.store(false, Ordering::Relaxed);
        engine.refresh_index("t").expect("retry refresh");

        // Exercise the merge defense directly: leave a registered segment in `flushed` before
        // merging it away, then delete one of its docs and prune tombstones with gc_deletes=0.
        let (stale_ulid, stale_reader, surviving_id) = {
            let state = SingleNodeEngine::lock(&shard);
            let seg = state.segments.first().expect("segment");
            let sec = SecurityContext::unrestricted();
            let (first_id, _) = seg
                .reader
                .id_primary_index(&sec)
                .iter()
                .next()
                .expect("entry")
                .expect("decode");
            (seg.ulid, Arc::clone(&seg.reader), first_id.to_owned())
        };
        // Simulate a stale reader surviving in `flushed` after a failed refresh.
        shard
            .readers
            .flushed
            .store(Arc::new(vec![Arc::clone(&stale_reader)]));
        assert!(shard.readers.flushed_reader(stale_ulid).is_some());
        engine
            .forcemerge_indices(&["t".to_owned()], Some(1), false, false)
            .expect("forcemerge");
        assert!(
            shard.readers.flushed_reader(stale_ulid).is_none(),
            "merge must remove retired ULIDs from flushed inside begin_segment_swap"
        );
        engine
            .delete_doc("t", &surviving_id, &WriteOptions::default())
            .expect("delete surviving_id");
        engine.refresh_index("t").expect("refresh after delete");
        let after_ms = vmap.now_ms().saturating_add(1_000);
        vmap.prune_deleted_at(after_ms, 0);
        assert!(
            engine
                .get_doc("t", &surviving_id, true, false)
                .expect("get after gc")
                .is_none(),
            "stale flushed reader must not resurrect deleted doc after merge and gc"
        );
        let create = WriteOptions {
            create_only: true,
            ..WriteOptions::default()
        };
        let recreated = engine
            .index_doc(
                "t",
                Some(&surviving_id),
                br#"{"title":"new","n":99}"#,
                &create,
            )
            .expect("create after delete + gc must not hit stale 409");
        assert_eq!(recreated.result, WriteResult::Created);
    }

    #[test]
    fn resize_collect_index_docs_keeps_newest_version_across_out_of_order_flushes() {
        let engine = engine();
        engine
            .create_index("t", br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#)
            .expect("create");
        let shard = engine.shard("t").expect("shard");
        let vmap = shard.pool.live_version_map();
        let flush_one = |seed: u8, seq: u64, ver: u64, val: u64| {
            let ulid = SegmentUlid::from_bytes([seed; 16]);
            let mut dwpt = quorix_index::DwptBuffer::new(ulid);
            let body = format!(r#"{{"n":{val}}}"#);
            let fields = [(
                quorix_common::FieldId::new(1),
                "n",
                quorix_index::dwpt::DwptFieldValue::Long(val as i64),
            )];
            let doc = quorix_index::dwpt::DwptDocument {
                id: quorix_index::id_index::DocumentId::user_provided("k").expect("valid id"),
                op_type: quorix_index::dwpt::DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::new(1),
                fields: &fields,
                raw_source: body.as_bytes(),
            };
            let seq_no = SeqNo::new(seq).expect("seq");
            dwpt.index_document(&doc, seq_no, ver)
                .expect("index into dwpt");
            let state = SingleNodeEngine::lock(&shard);
            let info = state.sink.flush_dwpt(&dwpt).expect("flush dwpt");
            state.sink.segment_attached(info.segment_ulid);
            let qseg = state.sink.reader(info.segment_ulid).expect("qseg");
            (info.segment_ulid, qseg)
        };
        // Flush newer version (seq_no 11, n=2) BEFORE older version (seq_no 10, n=1).
        let (u_new, q_new) = flush_one(0xA1, 11, 2, 2);
        let (u_old, q_old) = flush_one(0xA2, 10, 1, 1);
        assert!(vmap.get_or_published("k").is_some());
        let r_new = Arc::new(QsegSegmentReader::from_qseg(q_new, None, None).expect("r_new"));
        let r_old = Arc::new(QsegSegmentReader::from_qseg(q_old, None, None).expect("r_old"));
        assert!(shard.readers.add_flushed(r_new));
        assert!(shard.readers.add_flushed(r_old));
        vmap.retire_published(|u| u == u_new || u == u_old);
        {
            let mut state = SingleNodeEngine::lock(&shard);
            state.pending.insert(
                "k".to_owned(),
                PendingDoc {
                    seq_no: 10,
                    source: Bytes::from_static(br#"{"n":99}"#),
                    routing: None,
                },
            );
        }
        let docs = engine.collect_index_docs("t").expect("collect");
        let (_, src, _) = docs
            .into_iter()
            .find(|(id, _, _)| id == "k")
            .expect("k must be collected");
        assert_eq!(
            String::from_utf8_lossy(&src),
            r#"{"n":2}"#,
            "resize must keep the newest version, not an older out-of-order flush or stale pending"
        );
    }

    #[test]
    fn rollover_doc_count_counts_flushed_retired_docs_without_double_count() {
        let engine = small_buffer_engine();
        engine
            .index_doc(
                "t",
                Some("seed"),
                br#"{"title":"seed","n":0}"#,
                &WriteOptions::default(),
            )
            .expect("seed");
        let ids: Vec<String> = (0..6_000).map(|i| format!("d-{i}")).collect();
        bulk_write_docs(&engine, "t", &ids, 1);
        let shard = engine.shard("t").expect("shard");
        let vmap = shard.pool.live_version_map();
        let flushed = shard.readers.flushed_snapshot();
        assert!(!flushed.is_empty());
        assert!(vmap.live_len() < 6_000);
        let docs = || {
            engine
                .collect_rollover_stats("t", 0, 0)
                .expect("rollover stats")
                .docs
        };
        assert_eq!(
            docs(),
            6_001,
            "flushed-and-retired docs must still be counted"
        );

        let victim = ids
            .iter()
            .find(|id| {
                vmap.get_or_published(id).is_some_and(|e| {
                    e.segment_ulid
                        .is_some_and(|u| flushed.iter().any(|r| r.segment_ulid() == u))
                })
            })
            .expect("flushed victim")
            .clone();
        engine
            .delete_doc("t", &victim, &WriteOptions::default())
            .expect("delete");
        assert_eq!(docs(), 6_000);
        let other = ids
            .iter()
            .find(|id| {
                *id != &victim
                    && vmap.get_or_published(id).is_some_and(|e| {
                        e.segment_ulid
                            .is_some_and(|u| flushed.iter().any(|r| r.segment_ulid() == u))
                    })
            })
            .expect("other flushed doc")
            .clone();
        engine
            .index_doc(
                "t",
                Some(&other),
                br#"{"title":"updated","n":7}"#,
                &WriteOptions::default(),
            )
            .expect("overwrite");
        assert_eq!(docs(), 6_000);
        engine.refresh_index("t").expect("refresh");
        assert_eq!(docs(), 6_000, "promotion must not double-count");
    }

    #[test]
    fn semantic_drop_matches_checks_flushed_and_retired_documents() {
        let engine = small_buffer_engine();
        engine
            .index_doc(
                "t",
                Some("seed"),
                br#"{"title":"seed","n":0}"#,
                &WriteOptions::default(),
            )
            .expect("seed");
        let ids: Vec<String> = (0..6_000).map(|i| format!("d-{i}")).collect();
        bulk_write_docs(&engine, "t", &ids, 1);
        let shard = engine.shard("t").expect("shard");
        let vmap = shard.pool.live_version_map();
        let flushed = shard.readers.flushed_snapshot();
        let (victim, entry) = ids
            .iter()
            .find_map(|id| {
                let e = vmap.get_or_published(id)?;
                let u = e.segment_ulid?;
                flushed
                    .iter()
                    .any(|r| r.segment_ulid() == u)
                    .then_some((id.clone(), e))
            })
            .expect("flushed victim");
        let expected = Some((entry.seq_no.as_i64(), entry.primary_term.as_u64()));
        assert!(engine.semantic_drop_matches(&shard, &victim, expected));
        assert!(!engine.semantic_drop_matches(&shard, &victim, None));
        assert!(!engine.semantic_drop_matches(
            &shard,
            &victim,
            Some((entry.seq_no.as_i64() + 1, entry.primary_term.as_u64())),
        ));
    }

    #[test]
    fn retire_trim_is_rate_limited_and_batched() {
        let pending = AtomicU64::new(0);
        let last_ms = AtomicU64::new(0);
        for _ in 0..100 {
            assert!(!should_request_retire_trim_at(100, 100, &pending, &last_ms));
        }
        assert!(should_request_retire_trim_at(
            40_000, 1_000, &pending, &last_ms
        ));
        // 100 retirements within the next second fire zero extra times.
        for ms in 1_001..1_101 {
            assert!(!should_request_retire_trim_at(
                50_000, ms, &pending, &last_ms
            ));
        }
        assert!(should_request_retire_trim_at(1, 2_000, &pending, &last_ms));
    }

    #[test]
    fn realtime_get_survives_five_consecutive_flush_overwrite_races() {
        let engine = small_buffer_engine();
        engine
            .index_doc(
                "t",
                Some("seed"),
                br#"{"title":"seed","n":0}"#,
                &WriteOptions::default(),
            )
            .expect("seed");
        let shard = engine.shard("t").expect("shard");
        bulk_write_docs(&engine, "t", &["d-race".to_owned()], 1);
        let shard_hook = Arc::clone(&shard);
        let mut rounds = 0usize;
        BEFORE_READ_UNFLUSHED.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move |id| {
                assert_eq!(id, "d-race");
                rounds += 1;
                shard_hook.pool.flush_largest().expect("flush");
                // Overwrite directly through the pool (no ShardState lock) right before
                // `read_unflushed_source_until` so every optimistic round misses (4 times),
                // forcing the final locked `resolve_realtime_read` to serve `n=104`.
                let body = format!(r#"{{"title":"d-race","n":{}}}"#, 100 + rounds);
                let doc = quorix_index::dwpt::DwptDocument {
                    id: quorix_index::id_index::DocumentId::user_provided("d-race").expect("id"),
                    op_type: quorix_index::dwpt::DocOpType::Index,
                    concurrency: ConcurrencyCheck::None,
                    primary_term: PrimaryTerm::INITIAL,
                    fields: &[],
                    raw_source: body.as_bytes(),
                };
                shard_hook
                    .pool
                    .index_document(&doc)
                    .expect("concurrent pool write");
                rounds < 5
            }));
        });
        let got = engine
            .get_doc("t", "d-race", true, false)
            .expect("get must succeed without false 404")
            .expect("document must remain visible after 4 missed optimistic rounds");
        let parsed: serde_json::Value = serde_json::from_slice(&got.source).expect("json");
        assert_eq!(parsed["n"], 104);
        BEFORE_READ_UNFLUSHED.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }

    #[test]
    fn flushed_bound_keeps_overflow_segments_in_version_map() {
        let engine = small_buffer_engine();
        engine
            .index_doc(
                "t",
                Some("seed"),
                br#"{"title":"seed","n":0}"#,
                &WriteOptions::default(),
            )
            .expect("seed");
        let shard = engine.shard("t").expect("shard");
        // Count bound of 1 segment: subsequent flushes stay in `LiveVersionMap`.
        shard.readers.set_flushed_limits_for_test(1, u64::MAX);
        let ids: Vec<String> = (0..6_000).map(|i| format!("d-{i}")).collect();
        bulk_write_docs(&engine, "t", &ids, 1);
        assert!(shard.readers.flushed_snapshot().len() <= 1);
        assert!(shard.readers.flushed_rejected_count() > 0);
        // Rejected segments stay readable and keep exact `create` conflict checks.
        for &idx in &[0usize, 2_999, 5_999] {
            let id = format!("d-{idx}");
            assert!(
                engine
                    .get_doc("t", &id, true, false)
                    .expect("get")
                    .is_some(),
                "{id} must stay readable even when beyond flushed bound"
            );
            let create = WriteOptions {
                create_only: true,
                ..WriteOptions::default()
            };
            let err = engine
                .index_doc("t", Some(&id), br#"{"title":"dup","n":0}"#, &create)
                .expect_err("create conflict");
            assert_eq!(err.status_code(), 409);
        }
        // Refresh clears `flushed` so subsequent writes resume retiring cleanly.
        engine.refresh_index("t").expect("refresh");
        assert!(shard.readers.flushed_snapshot().is_empty());
        assert_eq!(shard.pool.live_version_map().len(), 0);
        assert_eq!(count_hits(&engine, "t", r#"{"match_all":{}}"#), 6_001);

        // Byte bound of 1 byte also refuses registration without losing documents.
        let before_rejected = shard.readers.flushed_rejected_count();
        shard.readers.set_flushed_limits_for_test(64, 1);
        bulk_write_docs(&engine, "t", &["after-byte-cap".to_owned()], 7);
        shard.pool.flush_largest().expect("flush");
        assert!(shard.readers.flushed_snapshot().is_empty());
        assert!(shard.readers.flushed_rejected_count() > before_rejected);
        assert!(
            engine
                .get_doc("t", "after-byte-cap", true, false)
                .expect("get")
                .is_some()
        );
    }

    #[test]
    fn failed_sealed_coexists_with_early_retired_segment_and_mixed_replace_flushed() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "m",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        engine
            .index_doc(
                "m",
                Some("seed"),
                br#"{"title":"seed","n":0}"#,
                &WriteOptions::default(),
            )
            .expect("seed");
        let shard = engine.shard("m").expect("shard");
        let vmap = shard.pool.live_version_map();

        // Flush S1 cleanly so all docs before the failure are retired from `vmap` and live in
        // `flushed`.
        bulk_write_docs(&engine, "m", &["flushed-1".to_owned()], 1);
        while shard.pool.flush_largest().expect("flush s1").is_some() {}
        let s1 = shard
            .readers
            .flushed_snapshot()
            .iter()
            .find(|r| {
                r.lookup_live_id(
                    &quorix_common::InternalSystemPrivilege::acquire_audited_internal("test"),
                    "flushed-1",
                    quorix_index::hash_doc_id("flushed-1"),
                )
                .is_some()
            })
            .expect("s1 in flushed")
            .clone();
        assert_eq!(vmap.len(), 0, "flushed docs must be retired from vmap");
        assert!(vmap.with_entry_locked("flushed-1", |e| {
            e.is_some_and(|e| e.segment_ulid == Some(s1.segment_ulid()))
        }));
        assert!(shard.readers.flushed_bloom.load().is_some());

        // Now fail segment writes so S2 stays in `failed_sealed` and `vmap` (`segment_ulid: None`).
        p.state().fail_write_all = true;
        bulk_write_docs(&engine, "m", &["kept-1".to_owned()], 2);
        assert!(shard.pool.flush_largest().is_err());
        assert_eq!(vmap.len(), 1);
        assert!(vmap.with_entry_locked("kept-1", |e| e.is_some_and(|e| e.segment_ulid.is_none())));
        assert!(!shard.readers.flushed_snapshot().is_empty());

        // Delete a flushed-and-retired doc while `kept-1` is in `failed_sealed`.
        engine
            .delete_doc("m", "flushed-1", &WriteOptions::default())
            .expect("delete flushed-1");
        assert!(
            engine
                .get_doc("m", "flushed-1", true, false)
                .expect("get deleted")
                .is_none()
        );
        assert!(
            engine
                .get_doc("m", "kept-1", true, false)
                .expect("get kept-1")
                .is_some()
        );
        // Exact rollover count: seed + kept-1 = 2 (flushed-1 deleted).
        let stats = engine
            .collect_rollover_stats("m", 0, 0)
            .expect("rollover stats");
        assert_eq!(stats.docs, 2);

        // Recover disk writes and refresh: S1 and S2 both promote cleanly with zero duplicates.
        p.state().fail_write_all = false;
        engine.refresh_index("m").expect("refresh");
        assert!(shard.readers.flushed_snapshot().is_empty());
        assert_eq!(vmap.live_len(), 0);
        assert!(vmap.with_entry_locked("flushed-1", |e| e.is_some_and(|e| e.deleted)));
        assert_eq!(count_hits(&engine, "m", r#"{"match_all":{}}"#), 2);
        assert!(
            engine
                .get_doc("m", "kept-1", true, false)
                .expect("get kept-1 after refresh")
                .is_some()
        );

        // Verify `replace_flushed`: ignores merges outside `flushed`, and clears `flushed_bloom`
        // when a merge mixes a segment in `flushed` with one outside `flushed`.
        let make_reader = |seed: u8, id: &str| {
            let ulid = SegmentUlid::from_bytes([seed; 16]);
            let mut dwpt = quorix_index::DwptBuffer::new(ulid);
            let body = format!(r#"{{"title":"{id}"}}"#);
            let doc = quorix_index::dwpt::DwptDocument {
                id: quorix_index::id_index::DocumentId::user_provided(id).expect("id"),
                op_type: quorix_index::dwpt::DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::new(1),
                fields: &[],
                raw_source: body.as_bytes(),
            };
            dwpt.index_document(&doc, SeqNo::new(100 + u64::from(seed)).expect("seq"), 1)
                .expect("index");
            let state = SingleNodeEngine::lock(&shard);
            let info = state.sink.flush_dwpt(&dwpt).expect("flush");
            let qseg = state.sink.reader(info.segment_ulid).expect("qseg");
            (
                info.segment_ulid,
                Arc::new(QsegSegmentReader::from_qseg(qseg, None, None).expect("reader")),
            )
        };
        let (u_in, r_in) = make_reader(0xC1, "in-flushed");
        let (u_out, _r_out) = make_reader(0xC2, "outside-flushed");
        let (u_merged, r_merged) = make_reader(0xC3, "outside-flushed");
        assert!(shard.readers.add_flushed(r_in));
        assert!(shard.readers.flushed_bloom.load().is_some());
        let p_none = shard
            .readers
            .try_reserve_replace(&[SegmentUlid::from_bytes([0xD0; 16])], &r_merged)
            .expect("unrelated merge reserves 0 bytes");
        shard.readers.commit_replace_flushed(
            &[SegmentUlid::from_bytes([0xD0; 16])],
            Arc::clone(&r_merged),
            p_none,
        );
        assert!(shard.readers.flushed_reader(u_merged).is_none());
        let p_mixed = shard
            .readers
            .try_reserve_replace(&[u_in, u_out], &r_merged)
            .expect("mixed merge fits budget");
        shard
            .readers
            .commit_replace_flushed(&[u_in, u_out], Arc::clone(&r_merged), p_mixed);
        assert!(shard.readers.flushed_reader(u_in).is_none());
        assert!(shard.readers.flushed_reader(u_merged).is_some());
        assert!(shard.readers.flushed_bloom.load().is_none());
        let found = shard.readers.lookup(
            "outside-flushed",
            quorix_index::hash_doc_id("outside-flushed"),
        );
        assert!(found.is_some_and(|v| v.segment_ulid == u_merged));
        let _ = s1;
    }

    #[test]
    fn node_flushed_budget_is_shared_and_reserved_at_fielddata_breaker() {
        let store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "nb-test"));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine =
            SingleNodeEngine::with_store_and_persistence(store, pools, 8 * 1024 * 1024, None)
                .expect("engine");
        let breakers = CircuitBreakerRegistry::from_budget(&MemoryBudget::from_total_bytes(
            64 * 1024 * 1024,
            MemoryProfile::Balanced,
        ));
        engine.set_breakers(breakers.clone());
        engine.create_index("a", b"{}").expect("create a");
        engine.create_index("b", b"{}").expect("create b");
        let shard_a = engine.shard("a").expect("shard a");
        let shard_b = engine.shard("b").expect("shard b");

        // Size budget so shard A's single reader + tiny 512 B bloom fits, while shard B is refused.
        let (_, r_a) = make_raw_flushed_reader(&shard_a, 0xE1, &[("a-1", 1, 200)]);
        let (_, r_b) = make_raw_flushed_reader(&shard_b, 0xE2, &[("b-1", 1, 200)]);
        let fit_cap = r_a.flushed_tracked_bytes() + 512;
        engine.flushed_budget.set_max_bytes_for_test(fit_cap);

        assert!(shard_a.readers.add_flushed(Arc::clone(&r_a)));
        assert_eq!(
            shard_a.readers.flushed_bloom_bytes.load(Ordering::Relaxed),
            512,
            "small shard must reserve a 512 B summary bloom, not 4 MiB"
        );
        assert!(
            !shard_b.readers.add_flushed(Arc::clone(&r_b)),
            "second shard must share the node-wide flushed budget"
        );
        breakers.flush_all_cached_credits();
        assert_eq!(
            breakers.estimated_bytes(quorix_common::BreakerKind::Fielddata),
            engine.flushed_budget.reserved_bytes()
        );
        assert_eq!(engine.flushed_budget.reserved_bytes(), fit_cap);

        // Deleting both indices releases every reserved byte back to the breaker.
        drop(shard_a);
        drop(shard_b);
        engine.delete_index("a").expect("delete a");
        engine.delete_index("b").expect("delete b");
        breakers.flush_all_cached_credits();
        assert_eq!(engine.flushed_budget.reserved_bytes(), 0);
        assert_eq!(
            breakers.estimated_bytes(quorix_common::BreakerKind::Fielddata),
            0
        );
    }

    #[test]
    fn mixed_merge_overflow_skips_replace_and_keeps_sources_intact() {
        let engine = engine();
        engine.create_index("t", b"{}").expect("create t");
        let shard = engine.shard("t").expect("shard");
        let (u_a, r_a) = make_raw_flushed_reader(&shard, 0xF1, &[("in-a", 1, 100)]);
        let (u_b, _r_b) = make_raw_flushed_reader(&shard, 0xF2, &[("out-b", 2, 100)]);
        // Use incompressible bodies in `r_m` so the merged segment is strictly larger than `r_a`.
        let u_m = SegmentUlid::from_bytes([0xF3; 16]);
        let r_m = {
            let mut dwpt = quorix_index::DwptBuffer::new(u_m);
            let mut rng = 0x9E37_79B9_7F4A_7C15u64;
            for &(id, seq) in &[("in-a", 1u64), ("out-b", 2u64)] {
                let mut payload = String::with_capacity(8_192);
                for _ in 0..8_192 {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    payload.push((b'a' + ((rng >> 32) as u8 % 26)) as char);
                }
                let body = format!(r#"{{"title":"{payload}"}}"#);
                let doc = quorix_index::dwpt::DwptDocument {
                    id: quorix_index::id_index::DocumentId::user_provided(id).expect("id"),
                    op_type: quorix_index::dwpt::DocOpType::Index,
                    concurrency: ConcurrencyCheck::None,
                    primary_term: PrimaryTerm::new(1),
                    fields: &[],
                    raw_source: body.as_bytes(),
                };
                dwpt.index_document(&doc, SeqNo::new(seq).expect("seq"), 1)
                    .expect("index");
            }
            let state = SingleNodeEngine::lock(&shard);
            let info = state.sink.flush_dwpt(&dwpt).expect("flush");
            let qseg = state.sink.reader(info.segment_ulid).expect("qseg");
            Arc::new(QsegSegmentReader::from_qseg(qseg, None, None).expect("reader"))
        };

        let a_cap = r_a.flushed_tracked_bytes() + 512;
        engine.flushed_budget.set_max_bytes_for_test(a_cap);
        assert!(shard.readers.add_flushed(r_a));
        assert!(
            shard
                .readers
                .try_reserve_replace(&[u_a, u_b], &r_m)
                .is_none(),
            "oversized mixed merge must be refused before replacing flushed readers"
        );
        assert!(shard.readers.flushed_reader(u_a).is_some());
        assert!(shard.readers.flushed_reader(u_m).is_none());
        assert_eq!(engine.flushed_budget.reserved_bytes(), a_cap);
        assert!(shard.readers.flushed_rejected_count() > 0);
    }

    #[test]
    fn bind_breakers_failure_keeps_old_reservation_and_returns_error() {
        let old_br = CircuitBreakerRegistry::from_budget(&MemoryBudget::from_total_bytes(
            64 * 1024 * 1024,
            MemoryProfile::Balanced,
        ));
        let tiny_br = CircuitBreakerRegistry::from_budget(&MemoryBudget::from_total_bytes(
            1024,
            MemoryProfile::Balanced,
        ));
        let budget = FlushedReadersBudget::for_breakers(&old_br);
        assert!(budget.try_reserve(16 * 1024));
        old_br.flush_all_cached_credits();
        assert_eq!(
            old_br.estimated_bytes(quorix_common::BreakerKind::Fielddata),
            16 * 1024
        );
        let err = budget.bind_breakers(tiny_br.clone());
        assert!(
            err.is_err(),
            "smaller breaker refusing held bytes must error"
        );
        old_br.flush_all_cached_credits();
        tiny_br.flush_all_cached_credits();
        assert_eq!(
            old_br.estimated_bytes(quorix_common::BreakerKind::Fielddata),
            16 * 1024,
            "failed bind_breakers must keep prior reservation intact"
        );
        assert_eq!(
            tiny_br.estimated_bytes(quorix_common::BreakerKind::Fielddata),
            0
        );
        assert_eq!(budget.reserved_bytes(), 16 * 1024);

        // Rebinding the same registry must be a no-op rather than reserving `held` a second time.
        budget
            .bind_breakers(old_br.clone())
            .expect("rebinding identical registry must succeed");
        old_br.flush_all_cached_credits();
        assert_eq!(
            old_br.estimated_bytes(quorix_common::BreakerKind::Fielddata),
            16 * 1024,
            "rebinding identical registry must not double-reserve"
        );
    }

    #[test]
    fn bloom_rebuild_error_disables_bloom_instead_of_publishing_incomplete_filter() {
        let engine = engine();
        engine.create_index("t", b"{}").expect("create t");
        let shard = engine.shard("t").expect("shard");
        let a_docs: Vec<String> = (0..300).map(|i| format!("a-{i}")).collect();
        let b_docs: Vec<String> = (0..300).map(|i| format!("b-{i}")).collect();
        let a_refs: Vec<(&str, u64, usize)> = a_docs
            .iter()
            .enumerate()
            .map(|(i, id)| (id.as_str(), 10 + i as u64, 16))
            .collect();
        let b_refs: Vec<(&str, u64, usize)> = b_docs
            .iter()
            .enumerate()
            .map(|(i, id)| (id.as_str(), 1000 + i as u64, 16))
            .collect();
        let (u_a, r_a) = make_raw_flushed_reader(&shard, 0xA4, &a_refs);
        let (_u_b, r_b) = make_raw_flushed_reader(&shard, 0xA5, &b_refs);
        let r_a_bytes = r_a.flushed_tracked_bytes();
        let r_b_bytes = r_b.flushed_tracked_bytes();

        assert!(shard.readers.add_flushed(r_a));
        assert!(shard.readers.flushed_bloom.load().is_some());
        assert_eq!(
            shard.readers.flushed_bloom_bytes.load(Ordering::Relaxed),
            512
        );

        // 300 + 300 = 600 > 409 triggers bloom rebuild; fail reading existing segment `u_a`.
        assert!(
            shard
                .readers
                .add_flushed_with_hashes_using(r_b, None, |reader, sec, visit| {
                    if reader.segment_ulid() == u_a {
                        return Err(QuorixError::StorageCorruption {
                            reason: "injected _id index read error".to_owned(),
                            caused_by: None,
                        });
                    }
                    visit_segment_id_hashes(reader, sec, visit)
                },)
        );
        assert!(shard.readers.flushed_bloom.load().is_none());
        assert!(shard.readers.flushed_bloom_disabled.load(Ordering::Relaxed));
        assert_eq!(shard.readers.flushed_bloom_bytes.load(Ordering::Relaxed), 0);
        assert_eq!(
            engine.flushed_budget.reserved_bytes(),
            r_a_bytes + r_b_bytes,
            "failed bloom rebuild must release both old and candidate bloom reservations"
        );
        // Every document in both segments remains resolvable via direct reader fallback.
        assert!(
            shard
                .readers
                .lookup("a-150", quorix_index::hash_doc_id("a-150"))
                .is_some_and(|v| v.segment_ulid == u_a)
        );
        assert!(
            shard
                .readers
                .lookup("b-150", quorix_index::hash_doc_id("b-150"))
                .is_some()
        );
    }

    #[test]
    fn rollover_doc_count_counts_nested_parent_as_one_across_map_flushed_and_published() {
        let engine = small_buffer_engine();
        engine
            .create_index(
                "nest",
                br#"{"settings":{"refresh_interval":"-1"},"mappings":{"properties":{"items":{"type":"nested","properties":{"k":{"type":"keyword"}}}}}}"#,
            )
            .expect("create nest");
        let docs = || {
            engine
                .collect_rollover_stats("nest", 0, 0)
                .expect("rollover stats")
                .docs
        };
        engine
            .index_doc(
                "nest",
                Some("p1"),
                br#"{"items":[{"k":"a"},{"k":"b"},{"k":"c"}]}"#,
                &WriteOptions::default(),
            )
            .expect("index nested");
        assert_eq!(docs(), 1, "unflushed map must count nested parent as 1");

        let shard = engine.shard("nest").expect("shard nest");
        while shard.pool.flush_largest().expect("flush").is_some() {}
        assert!(!shard.readers.flushed_snapshot().is_empty());
        assert_eq!(shard.pool.live_version_map().len(), 0);
        assert_eq!(docs(), 1, "flushed segment must count nested parent as 1");

        engine.refresh_index("nest").expect("refresh nest");
        assert_eq!(docs(), 1, "published segment must count nested parent as 1");

        engine
            .delete_doc("nest", "p1", &WriteOptions::default())
            .expect("delete p1");
        assert_eq!(docs(), 0);
        engine.refresh_index("nest").expect("refresh delete");
        assert_eq!(docs(), 0);

        engine
            .index_doc(
                "nest",
                Some("p1"),
                br#"{"items":[{"k":"d"},{"k":"e"},{"k":"f"}]}"#,
                &WriteOptions::default(),
            )
            .expect("re-index nested");
        assert_eq!(docs(), 1);
        engine.refresh_index("nest").expect("refresh re-index");
        assert_eq!(docs(), 1);
    }

    #[test]
    fn overflow_merge_never_resurrects_older_version_or_deleted_doc() {
        let engine = engine();
        engine.create_index("t", b"{}").expect("create t");
        let shard = engine.shard("t").expect("shard");
        let vmap = shard.pool.live_version_map();

        // Segment A holds v1 of `doc-upd` and `doc-del`; segment C (not in merge) holds v2 of
        // `doc-upd`. Both A and C are in `flushed` (already retired from `vmap`).
        let (u_a, r_a) =
            make_raw_flushed_reader(&shard, 0xB1, &[("doc-upd", 1, 100), ("doc-del", 2, 100)]);
        let (_u_c, r_c) = make_raw_flushed_reader(&shard, 0xB2, &[("doc-upd", 5, 100)]);
        // Segment C's `doc-upd` must use version 2 (seq_no 5).
        let (u_c_v2, r_c_v2) = {
            let ulid = SegmentUlid::from_bytes([0xB3; 16]);
            let mut dwpt = quorix_index::DwptBuffer::new(ulid);
            let body = br#"{"title":"v2"}"#;
            let doc = quorix_index::dwpt::DwptDocument {
                id: quorix_index::id_index::DocumentId::user_provided("doc-upd").expect("id"),
                op_type: quorix_index::dwpt::DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::new(1),
                fields: &[],
                raw_source: body,
            };
            dwpt.index_document(&doc, SeqNo::new(5).expect("seq"), 2)
                .expect("index v2");
            let state = SingleNodeEngine::lock(&shard);
            let info = state.sink.flush_dwpt(&dwpt).expect("flush");
            let qseg = state.sink.reader(info.segment_ulid).expect("qseg");
            (
                info.segment_ulid,
                Arc::new(QsegSegmentReader::from_qseg(qseg, None, None).expect("reader")),
            )
        };
        let _ = _u_c;
        let _ = r_c;
        // Also simulate an unregistered merged output M of A that exceeds the flushed budget.
        let u_m = SegmentUlid::from_bytes([0xB4; 16]);
        let r_m = {
            let mut dwpt = quorix_index::DwptBuffer::new(u_m);
            let mut rng = 0x517C_C1B7_2722_0A95u64;
            for &(id, seq) in &[("doc-upd", 1u64), ("doc-del", 2u64)] {
                let mut payload = String::with_capacity(8_192);
                for _ in 0..8_192 {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    payload.push((b'a' + ((rng >> 32) as u8 % 26)) as char);
                }
                let body = format!(r#"{{"title":"v1-{payload}"}}"#);
                let doc = quorix_index::dwpt::DwptDocument {
                    id: quorix_index::id_index::DocumentId::user_provided(id).expect("id"),
                    op_type: quorix_index::dwpt::DocOpType::Index,
                    concurrency: ConcurrencyCheck::None,
                    primary_term: PrimaryTerm::new(1),
                    fields: &[],
                    raw_source: body.as_bytes(),
                };
                dwpt.index_document(&doc, SeqNo::new(seq).expect("seq"), 1)
                    .expect("index v1");
            }
            let state = SingleNodeEngine::lock(&shard);
            let info = state.sink.flush_dwpt(&dwpt).expect("flush");
            let qseg = state.sink.reader(info.segment_ulid).expect("qseg");
            Arc::new(QsegSegmentReader::from_qseg(qseg, None, None).expect("reader"))
        };
        let cap = r_a.flushed_tracked_bytes() + r_c_v2.flushed_tracked_bytes() + 512;
        engine.flushed_budget.set_max_bytes_for_test(cap);
        assert!(shard.readers.add_flushed(r_a));
        assert!(shard.readers.add_flushed(r_c_v2));
        // Mark `doc-del` deleted via the version map (simulating a delete after segment A retired).
        vmap.delete("doc-del", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
            .expect("delete doc-del");

        // Attempt the oversized merge replacement: budget refuses and keeps A and C intact.
        assert!(shard.readers.try_reserve_replace(&[u_a], &r_m).is_none());
        assert!(shard.readers.flushed_reader(u_a).is_some());
        assert!(shard.readers.flushed_reader(u_c_v2).is_some());
        assert!(shard.readers.flushed_reader(u_m).is_none());

        let entry_upd = vmap.get_or_published("doc-upd").expect("doc-upd visible");
        assert_eq!(
            (
                entry_upd.version,
                entry_upd.seq_no.as_i64(),
                entry_upd.segment_ulid
            ),
            (2, 5, Some(u_c_v2)),
            "overflow merge must never resurrect v1 over C's v2"
        );
        let stale_check = engine.index_doc(
            "t",
            Some("doc-upd"),
            br#"{"title":"bad"}"#,
            &WriteOptions {
                if_seq_no: Some(1),
                if_primary_term: Some(1),
                ..WriteOptions::default()
            },
        );
        assert_eq!(
            stale_check
                .expect_err("stale seq_no must 409")
                .status_code(),
            409
        );
        let create_upd = engine.index_doc(
            "t",
            Some("doc-upd"),
            br#"{"title":"dup"}"#,
            &WriteOptions {
                create_only: true,
                ..WriteOptions::default()
            },
        );
        assert_eq!(
            create_upd.expect_err("create on v2 must 409").status_code(),
            409
        );
        assert!(
            engine
                .get_doc("t", "doc-del", true, false)
                .expect("get doc-del")
                .is_none(),
            "deleted doc must not resurrect as live"
        );
        assert!(
            vmap.with_entry_locked("doc-del", |e| e.is_none_or(|e| e.deleted)),
            "deleted doc must not resurrect as live in vmap"
        );
    }

    #[test]
    fn small_flushed_budget_skips_refused_merges_and_bounds_segments_over_200_flushes() {
        let engine = engine();
        engine
            .create_index("t", br#"{"settings":{"refresh_interval":"-1"}}"#)
            .expect("create t");
        let shard = engine.shard("t").expect("shard");

        let write_flush = |batch: usize| {
            let mut rng = 0xD1B5_4A32_D192_ED03u64 ^ (batch as u64).wrapping_mul(0x9E37_79B9);
            for j in 0..5usize {
                let mut payload = String::with_capacity(1_024);
                for _ in 0..1_024 {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    payload.push((b'a' + ((rng >> 32) as u8 % 26)) as char);
                }
                let id = format!("b{batch}-d{j}");
                let body = format!(r#"{{"p":"{payload}"}}"#);
                engine
                    .index_doc("t", Some(&id), body.as_bytes(), &WriteOptions::default())
                    .expect("index");
            }
            while shard.pool.flush_largest().expect("flush").is_some() {}
        };

        // First flush fits in `flushed`; clamp budget just above it so every later flush stays
        // untracked and every mixed candidate exceeds the node budget.
        write_flush(0);
        assert_eq!(shard.readers.flushed_snapshot().len(), 1);
        let tight_cap = engine.flushed_budget.reserved_bytes() + 512;
        engine.flushed_budget.set_max_bytes_for_test(tight_cap);

        let mut max_unreg = 0usize;
        let mut max_total = 0usize;
        for batch in 1..200 {
            write_flush(batch);
            SingleNodeEngine::run_background_compaction(&shard, None).expect("compact");
            let state = SingleNodeEngine::lock(&shard);
            let unreg = state.sink.unregistered_segments().len();
            let total = state.segments.len() + unreg;
            max_unreg = max_unreg.max(unreg);
            max_total = max_total.max(total);
        }

        let (discarded, refused_count) = {
            let state = SingleNodeEngine::lock(&shard);
            (
                state.discarded_unregistered_merges,
                state.refused_unregistered_merges.len(),
            )
        };
        assert_eq!(
            discarded, 0,
            "mixed merges refused by budget must be skipped before compaction (refused={refused_count})"
        );
        assert!(
            max_unreg <= MAX_FLUSHED_UNPUBLISHED_SEGMENTS,
            "unregistered segments must stay bounded, saw peak {max_unreg}"
        );
        assert!(
            max_total <= MAX_FLUSHED_UNPUBLISHED_SEGMENTS + 16,
            "total segments must stay bounded, saw peak {max_total}"
        );
        assert!(
            shard.readers.flushed_rejected_count() > 0,
            "tight budget must have refused subsequent flushes"
        );

        engine.refresh_index("t").expect("refresh");
        let count = engine
            .count(&["t".to_owned()], &CountRequest::new(Query::match_all()))
            .expect("count")
            .response
            .count;
        assert_eq!(
            count, 1_000,
            "all 200 * 5 flushed documents must remain searchable"
        );
    }
}
