use super::*;

pub(super) type FilterCacheKey = (u64, SegmentUlid, u64, String);

pub(super) const MAX_FILTER_CACHE_ENTRIES: usize = 1024;

/// Upper bound on the heap bytes held by cached filter bitsets (64 MiB).
pub(super) const MAX_FILTER_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Per-segment filter match set kept as packed 64-bit words (one 1024-doc window is 16 words).
pub(super) type FilterBitset = Arc<quorix_common::FixedBitset>;

/// One segment's filter evaluation: match bitset, per-doc scores (only when scores were
/// requested) and the number of matches when the executor already counted them.
pub(super) type SegmentFilterEval = (quorix_query::SegmentFilterMatch, Option<usize>);

/// Runs the query of every index over all segments of that index, so that the scores use the
/// statistics of the whole shard. Returns the matches and the scores of each segment.
pub(super) fn knn_ef_search_setting(extra: &BTreeMap<String, String>) -> Option<usize> {
    extra
        .get("knn.algo_param.ef_search")
        .or_else(|| extra.get("index.knn.algo_param.ef_search"))
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= 2)
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(super) fn scored_matches_per_segment(
    segments: &[Arc<dyn SegmentReader>],
    owners: &[usize],
    per_target_queries: &[Query],
    target_ef_search: &[Option<usize>],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
    breakers: &CircuitBreakerRegistry,
    cancel: &CancellationToken,
    min_score: Option<f32>,
) -> QuorixResult<(
    Vec<quorix_agg::SegmentMatches>,
    Vec<hashbrown::HashMap<u32, f32>>,
)> {
    let bitset_bytes: u64 = segments
        .iter()
        .map(|s| u64::from(s.effective_live_docs(sec).max_doc()).div_ceil(8))
        .sum();
    let _req_res = breakers.reserve(quorix_common::BreakerKind::Request, bitset_bytes)?;
    let mut hits: Vec<Vec<quorix_query::SearchHit>> = vec![Vec::new(); segments.len()];
    for (target, query) in per_target_queries.iter().enumerate() {
        let ordinals: Vec<usize> = (0..segments.len())
            .filter(|&i| owners.get(i).copied().unwrap_or(0) == target)
            .collect();
        let shard: Vec<&dyn SegmentReader> =
            ordinals.iter().map(|&i| segments[i].as_ref()).collect();
        let rewritten_opt = quorix_query::rewrite_knn_if_needed(
            query,
            &quorix_query::KnnRewriteContext {
                segments: &shard,
                sec,
                analyzers,
                cancel,
                breakers: Some(breakers),
                keep_explain_meta: false,
                index_ef_search: target_ef_search.get(target).copied().flatten(),
            },
        )?;
        let effective = rewritten_opt.as_ref().unwrap_or(query);
        let result = quorix_query::execute_query_on_shard(
            effective,
            &shard,
            sec,
            analyzers,
            quorix_query::QueryExecOptions {
                knn_checked: true,
                ..quorix_query::QueryExecOptions::default()
            },
        )?;
        for hit in result.hits {
            if min_score.is_some_and(|threshold| {
                !matches!(
                    hit.score.partial_cmp(&threshold),
                    Some(std::cmp::Ordering::Equal | std::cmp::Ordering::Greater)
                )
            }) {
                continue;
            }
            hits[ordinals[hit.segment_index]].push(hit);
        }
    }
    Ok(hits
        .into_iter()
        .zip(segments)
        .map(|(hits, segment)| {
            let max_doc = segment.effective_live_docs(sec).max_doc();
            (
                quorix_agg::SegmentMatches::bitset(Arc::new(bitset_from_hits(max_doc, &hits))),
                hits.iter().map(|h| (h.doc_id, h.score)).collect(),
            )
        })
        .unzip())
}

/// A cached per-segment filter result: empty, all live docs, dense bitset with cached count,
/// or sorted ids when matches are sparse.
#[derive(Clone)]
pub(super) enum CachedFilter {
    Empty,
    All,
    Dense { bits: FilterBitset, ones: u64 },
    Sparse { ids: Arc<[u32]> },
}

impl CachedFilter {
    /// Packs `bits` sparsely when `matches * 32 < max_doc` (4 bytes/match vs 1 bit/doc).
    pub(super) fn from_bitset(bits: &FilterBitset) -> Self {
        use quorix_common::BitsetView;
        Self::from_bitset_counted(bits, bits.count_ones() as usize)
    }

    /// Like [`Self::from_bitset`] for callers that already know the number of set bits.
    pub(super) fn from_bitset_counted(bits: &FilterBitset, matches: usize) -> Self {
        use quorix_common::BitsetView;
        if matches == 0 {
            return Self::Empty;
        }
        let len_bits = bits.len_bits();
        if matches.saturating_mul(32) < len_bits as usize {
            let mut ids = Vec::with_capacity(matches);
            let mut next = bits.next_set_bit(0);
            while let Some(doc) = next {
                ids.push(doc);
                next = doc.checked_add(1).and_then(|n| bits.next_set_bit(n));
            }
            Self::Sparse { ids: ids.into() }
        } else {
            Self::Dense {
                bits: Arc::clone(bits),
                ones: matches as u64,
            }
        }
    }

    /// Match set for aggregation workers; sparse entries hand out their sorted ids directly
    /// (no expansion into a bitset) and dense entries retain their precomputed popcount.
    pub(super) fn to_matches(&self) -> quorix_agg::SegmentMatches {
        match self {
            Self::Empty => quorix_agg::SegmentMatches::none(),
            Self::All => quorix_agg::SegmentMatches::all(),
            Self::Dense { bits, ones } => {
                quorix_agg::SegmentMatches::bitset_counted(Arc::clone(bits), *ones)
            }
            Self::Sparse { ids } => quorix_agg::SegmentMatches::sorted_ids(Arc::clone(ids)),
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Empty | Self::All => 0,
            Self::Dense { bits, .. } => filter_bitset_bytes(bits),
            Self::Sparse { ids, .. } => ids.len().saturating_mul(std::mem::size_of::<u32>()),
        }
    }
}

pub(super) fn reserve_cache_bytes(
    reservation: &mut Option<quorix_common::MemoryReservation>,
    breakers: Option<&CircuitBreakerRegistry>,
    bytes: usize,
) -> bool {
    let Some(reg) = breakers else {
        return true;
    };
    let target = bytes as u64;
    match reservation {
        Some(res) => {
            if target > res.bytes() {
                res.grow(target - res.bytes()).is_ok()
            } else {
                res.shrink(res.bytes() - target);
                true
            }
        }
        None => match reg.reserve(quorix_common::BreakerKind::Fielddata, target) {
            Ok(res) => {
                *reservation = Some(res);
                true
            }
            Err(_) => false,
        },
    }
}

/// Bounded filter cache: tracks bytes with a running counter, evicts oldest entries first, and
/// accounts retained bytes against [`quorix_common::BreakerKind::Fielddata`].
pub(super) struct FilterCache {
    pub(super) map: hashbrown::HashMap<FilterCacheKey, CachedFilter>,
    pub(super) order: std::collections::VecDeque<FilterCacheKey>,
    pub(super) bytes: usize,
    pub(super) max_bytes: usize,
    pub(super) breakers: Option<CircuitBreakerRegistry>,
    pub(super) reservation: Option<quorix_common::MemoryReservation>,
    pub(super) hits: AtomicU64,
    pub(super) misses: AtomicU64,
    pub(super) cache_count: u64,
    pub(super) evictions: u64,
}

impl Default for FilterCache {
    fn default() -> Self {
        Self {
            map: hashbrown::HashMap::new(),
            order: std::collections::VecDeque::new(),
            bytes: 0,
            max_bytes: MAX_FILTER_CACHE_BYTES,
            breakers: None,
            reservation: None,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            cache_count: 0,
            evictions: 0,
        }
    }
}

impl FilterCache {
    pub(super) fn with_budget(budget: &MemoryBudget) -> Self {
        Self {
            max_bytes: (budget.foyer_cache_bytes / 4)
                .clamp(1024 * 1024, MAX_FILTER_CACHE_BYTES as u64) as usize,
            ..Self::default()
        }
    }

    pub(super) fn bind_breakers(&mut self, breakers: CircuitBreakerRegistry) {
        let cap = (breakers.limit_bytes(quorix_common::BreakerKind::Fielddata) / 10)
            .clamp(1024 * 1024, MAX_FILTER_CACHE_BYTES as u64) as usize;
        self.max_bytes = cap;
        self.reservation = None;
        self.breakers = Some(breakers);
        while self.bytes > self.max_bytes && !self.order.is_empty() {
            if let Some(oldest) = self.order.pop_front()
                && let Some(old) = self.map.remove(&oldest)
            {
                self.bytes = self.bytes.saturating_sub(old.heap_bytes());
                self.evictions = self.evictions.saturating_add(1);
            }
        }
        if !reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), self.bytes) {
            self.evictions = self.evictions.saturating_add(self.map.len() as u64);
            self.map.clear();
            self.order.clear();
            self.bytes = 0;
            self.reservation = None;
        } else if self.bytes == 0 {
            self.reservation = None;
        }
    }

    pub(super) fn get(&self, key: &FilterCacheKey) -> Option<quorix_agg::SegmentMatches> {
        let hit = self.map.get(key).map(CachedFilter::to_matches);
        if hit.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    fn stats(&self) -> quorix_query::QueryCacheStatsSnapshot {
        quorix_query::QueryCacheStatsSnapshot {
            memory_size_in_bytes: self.bytes as u64,
            hit_count: self.hits.load(Ordering::Relaxed),
            miss_count: self.misses.load(Ordering::Relaxed),
            cache_size: self.map.len() as u64,
            cache_count: self.cache_count,
            evictions: self.evictions,
        }
    }

    /// Inserts `value`; an entry larger than the whole budget is rejected without touching the
    /// rest, otherwise the oldest entries are evicted until it fits.
    pub(super) fn insert(&mut self, key: FilterCacheKey, value: CachedFilter) {
        let size = value.heap_bytes();
        if size > self.max_bytes || self.map.contains_key(&key) {
            return;
        }
        while self.map.len() >= MAX_FILTER_CACHE_ENTRIES
            || self.bytes.saturating_add(size) > self.max_bytes
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(old) = self.map.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(old.heap_bytes());
                self.evictions = self.evictions.saturating_add(1);
            }
        }
        let next_bytes = self.bytes.saturating_add(size);
        if !reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), next_bytes) {
            let _ = reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), self.bytes);
            return;
        }
        self.bytes = next_bytes;
        self.cache_count = self.cache_count.saturating_add(1);
        self.order.push_back(key.clone());
        self.map.insert(key, value);
    }

    pub(super) fn evict_segment(&mut self, cache_id: u64) {
        if cache_id == 0 {
            return;
        }
        let mut removed = 0usize;
        self.order.retain(|k| {
            if k.0 == cache_id {
                if let Some(old) = self.map.remove(k) {
                    removed = removed.saturating_add(old.heap_bytes());
                }
                false
            } else {
                true
            }
        });
        if removed > 0 {
            self.bytes = self.bytes.saturating_sub(removed);
            if self.bytes == 0 {
                self.reservation = None;
            } else {
                let _ =
                    reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), self.bytes);
            }
        }
    }
}

#[inline]
pub(super) fn filter_bitset_bytes(bits: &quorix_common::FixedBitset) -> usize {
    use quorix_common::BitsetView;
    bits.word_count().saturating_mul(std::mem::size_of::<u64>())
}

/// Builds a segment match bitset from query hits; duplicate hits collapse naturally.
pub(super) fn bitset_from_hits(
    max_doc: u32,
    hits: &[quorix_query::SearchHit],
) -> quorix_common::FixedBitset {
    let len = hits
        .iter()
        .map(|h| h.doc_id.saturating_add(1))
        .max()
        .unwrap_or(0)
        .max(max_doc);
    let mut bits = quorix_common::FixedBitset::new_empty(len);
    for hit in hits {
        bits.set(hit.doc_id);
    }
    bits
}

pub(crate) const MAX_REQUEST_CACHE_ENTRIES: usize = 512;

/// Upper bound on total heap bytes retained by the shard request cache (`16 MiB`).
pub(crate) const MAX_REQUEST_CACHE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct RequestCacheKey {
    /// Sorted per-index `(IndexUuid, [(SegmentUlid, del_gen)])` generation fingerprint.
    pub(crate) shard_generations: Vec<(IndexUuid, Vec<(SegmentUlid, u64)>)>,
    pub(crate) security_epoch: u64,
    pub(crate) principal_id: String,
    pub(crate) tenant: quorix_common::Tenant,
    pub(crate) body: Vec<u8>,
    pub(crate) query_params: String,
}

pub(super) fn request_cache_entry_bytes(key: &RequestCacheKey, value: &Bytes) -> usize {
    key.body
        .len()
        .saturating_add(key.query_params.len())
        .saturating_add(key.principal_id.len())
        .saturating_add(value.len())
}

pub(crate) struct RequestCache {
    pub(super) entries: hashbrown::HashMap<RequestCacheKey, Bytes>,
    pub(super) order: std::collections::VecDeque<RequestCacheKey>,
    pub(super) bytes: usize,
    pub(super) max_bytes: usize,
    pub(super) max_entry_bytes: usize,
    pub(super) breakers: Option<CircuitBreakerRegistry>,
    pub(super) reservation: Option<quorix_common::MemoryReservation>,
}

impl std::fmt::Debug for RequestCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestCache")
            .field("entries", &self.entries.len())
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl Default for RequestCache {
    fn default() -> Self {
        Self {
            entries: hashbrown::HashMap::new(),
            order: std::collections::VecDeque::new(),
            bytes: 0,
            max_bytes: MAX_REQUEST_CACHE_BYTES,
            max_entry_bytes: MAX_REQUEST_CACHE_BYTES / 4,
            breakers: None,
            reservation: None,
        }
    }
}

impl RequestCache {
    pub(super) fn with_budget(budget: &MemoryBudget) -> Self {
        let max_bytes = (budget.foyer_cache_bytes / 8)
            .clamp(512 * 1024, MAX_REQUEST_CACHE_BYTES as u64) as usize;
        Self {
            max_bytes,
            max_entry_bytes: max_bytes / 4,
            ..Self::default()
        }
    }

    pub(super) fn bind_breakers(&mut self, breakers: CircuitBreakerRegistry) {
        let cap = (breakers.limit_bytes(quorix_common::BreakerKind::Fielddata) / 16)
            .clamp(512 * 1024, MAX_REQUEST_CACHE_BYTES as u64) as usize;
        self.max_bytes = cap;
        self.max_entry_bytes = cap / 4;
        self.reservation = None;
        self.breakers = Some(breakers);
        while self.bytes > self.max_bytes && !self.order.is_empty() {
            if let Some(oldest) = self.order.pop_front()
                && let Some(old) = self.entries.remove(&oldest)
            {
                self.bytes = self
                    .bytes
                    .saturating_sub(request_cache_entry_bytes(&oldest, &old));
            }
        }
        if !reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), self.bytes) {
            self.clear();
        } else if self.bytes == 0 {
            self.reservation = None;
        }
    }

    pub(crate) fn get(&self, key: &RequestCacheKey) -> Option<Bytes> {
        self.entries.get(key).cloned()
    }

    pub(crate) fn insert(&mut self, key: RequestCacheKey, value: Bytes) {
        let new_size = request_cache_entry_bytes(&key, &value);
        if new_size > self.max_entry_bytes || new_size > self.max_bytes {
            return;
        }
        if let Some(old) = self.entries.get(&key) {
            let old_size = request_cache_entry_bytes(&key, old);
            let next_bytes = self.bytes.saturating_sub(old_size).saturating_add(new_size);
            if next_bytes > self.max_bytes {
                return;
            }
            if !reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), next_bytes) {
                return;
            }
            self.bytes = next_bytes;
            self.entries.insert(key, value);
            return;
        }
        while self.entries.len() >= MAX_REQUEST_CACHE_ENTRIES
            || self.bytes.saturating_add(new_size) > self.max_bytes
        {
            let Some(oldest) = self.order.pop_front() else {
                self.entries.clear();
                self.bytes = 0;
                break;
            };
            if let Some(old) = self.entries.remove(&oldest) {
                self.bytes = self
                    .bytes
                    .saturating_sub(request_cache_entry_bytes(&oldest, &old));
            }
        }
        let next_bytes = self.bytes.saturating_add(new_size);
        if !reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), next_bytes) {
            let _ = reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), self.bytes);
            return;
        }
        self.bytes = next_bytes;
        self.order.push_back(key.clone());
        self.entries.insert(key, value);
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.bytes = 0;
        self.reservation = None;
    }

    pub(crate) fn evict_segment(&mut self, ulid: SegmentUlid) {
        let mut removed = 0usize;
        self.order.retain(|k| {
            let matches = k
                .shard_generations
                .iter()
                .any(|(_, segs)| segs.iter().any(|(u, _)| *u == ulid));
            if matches {
                if let Some(old) = self.entries.remove(k) {
                    removed = removed.saturating_add(request_cache_entry_bytes(k, &old));
                }
                false
            } else {
                true
            }
        });
        self.shrink_after_evict(removed);
    }

    pub(crate) fn evict_index(&mut self, uuid: IndexUuid) {
        let mut removed = 0usize;
        self.order.retain(|k| {
            let matches = k.shard_generations.iter().any(|(id, _)| *id == uuid);
            if matches {
                if let Some(old) = self.entries.remove(k) {
                    removed = removed.saturating_add(request_cache_entry_bytes(k, &old));
                }
                false
            } else {
                true
            }
        });
        self.shrink_after_evict(removed);
    }

    fn shrink_after_evict(&mut self, removed: usize) {
        if removed == 0 {
            return;
        }
        self.bytes = self.bytes.saturating_sub(removed);
        if self.bytes == 0 {
            self.reservation = None;
        } else {
            let _ = reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), self.bytes);
        }
    }

    /// Bytes the cached answers of the searches that touch the index `uuid` hold, keys included;
    /// an entry over several indices is shared equally.
    pub(crate) fn bytes_of(&self, uuid: IndexUuid) -> u64 {
        let mut total = 0u64;
        for (key, value) in &self.entries {
            let owners = key.shard_generations.len() as u64;
            if owners == 0 || !key.shard_generations.iter().any(|(id, _)| *id == uuid) {
                continue;
            }
            let size = (key.body.len() + key.query_params.len() + key.principal_id.len()) as u64
                + value.len() as u64;
            total = total.saturating_add(size / owners);
        }
        total
    }
}

impl SingleNodeEngine {
    /// Returns combined counters for the node filter cache and the segment filter bitset cache.
    pub(crate) fn query_cache_stats(&self) -> quorix_query::QueryCacheStatsSnapshot {
        let mut total = self
            .filter_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .stats();
        total.add(&self.segment_filter_cache.stats());
        total
    }

    /// Identity of the pinned segments of every index, part of the request cache key; `None` when
    /// the request cache of one of the indices is disabled.
    #[allow(clippy::type_complexity)]
    pub(crate) fn request_cache_snapshot(
        &self,
        scope: &SearchScope,
    ) -> Option<Vec<(IndexUuid, Vec<(SegmentUlid, u64)>)>> {
        let snapshot = scope.snapshot.as_ref();
        let count = scope.group_count();
        let mut shard_generations = Vec::with_capacity(count);
        for group in 0..count {
            let Some(shard) = scope.group_shard(group) else {
                continue;
            };
            {
                let state = Self::lock(shard);
                let extra = &state.metadata.settings.extra;
                let disabled = extra
                    .get("index.requests.cache.enable")
                    .or_else(|| extra.get("requests.cache.enable"))
                    .is_some_and(|v| v.trim().eq_ignore_ascii_case("false"));
                if disabled {
                    return None;
                }
            }
            let range = scope.group_segment_range(group);
            let mut segs: Vec<(SegmentUlid, u64)> = snapshot.ulids[range.clone()]
                .iter()
                .copied()
                .zip(snapshot.del_gens[range].iter().copied())
                .collect();
            segs.sort_unstable();
            shard_generations.push((shard.uuid, segs));
        }
        shard_generations.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        Some(shard_generations)
    }

    pub(crate) fn get_request_cache(&self, key: &RequestCacheKey) -> Option<Bytes> {
        let cache = self.request_cache.read().unwrap_or_else(|p| p.into_inner());
        cache.get(key)
    }

    pub(crate) fn put_request_cache(&self, key: RequestCacheKey, value: Bytes) {
        let mut cache = self
            .request_cache
            .write()
            .unwrap_or_else(|p| p.into_inner());
        cache.insert(key, value);
    }

    pub(crate) fn request_cache_bytes_of(&self, uuid: IndexUuid) -> u64 {
        self.request_cache
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .bytes_of(uuid)
    }

    pub(crate) fn clear_request_cache(&self) {
        let mut cache = self
            .request_cache
            .write()
            .unwrap_or_else(|p| p.into_inner());
        cache.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_bitset_round_trips_hits_into_windows_and_counts() {
        use quorix_common::{BitsetView, SegmentUlid};
        let hit = |doc_id: u32| quorix_query::SearchHit {
            segment_index: 0,
            segment_ulid: SegmentUlid::from_bytes([1; 16]),
            doc_id,
            score: 1.0,
        };
        // Unsorted with a duplicate: set semantics dedupe and order is irrelevant.
        let hits = [
            hit(2000),
            hit(3),
            hit(1024),
            hit(3),
            hit(1023),
            hit(63),
            hit(64),
        ];
        let bits = bitset_from_hits(2100, &hits);
        assert_eq!(bits.count_ones(), 6);
        let matches = quorix_agg::SegmentMatches::bitset(Arc::new(bits));
        assert_eq!(&*matches.doc_ids(2100), &[3, 63, 64, 1023, 1024, 2000][..]);

        let mut mask = quorix_query::SelectionMask::new_empty();
        let mut cursor = matches.cursor();
        assert!(cursor.fill(0, 2100, &mut mask));
        let set: Vec<usize> = (0..quorix_query::MICRO_BATCH_DOCS)
            .filter(|&i| mask.is_set(i))
            .collect();
        assert_eq!(set, vec![3, 63, 64, 1023]);
        // The previous window content must be overwritten, and a window past the end is empty.
        assert!(cursor.fill(1024, 2100, &mut mask));
        assert!(mask.is_set(0) && mask.is_set(2000 - 1024) && !mask.is_set(3));
        assert!(!cursor.fill(4096, 2100, &mut mask));
        assert!((0..quorix_query::MICRO_BATCH_DOCS).all(|i| !mask.is_set(i)));
    }

    #[test]
    fn sparse_filter_results_are_cached_compactly_and_roundtrip() {
        let mut bits = quorix_common::FixedBitset::new_empty(100_000);
        for d in [3_u32, 70, 99_999] {
            bits.set(d);
        }
        let bits = Arc::new(bits);
        let cached = CachedFilter::from_bitset(&bits);
        assert!(matches!(cached, CachedFilter::Sparse { .. }));
        assert_eq!(cached.heap_bytes(), 12);
        // A cache hit hands the sorted ids out directly; nothing is expanded into a bitset.
        let back = cached.to_matches();
        assert_eq!(back.count(100_000), 3);
        assert_eq!(&*back.doc_ids(100_000), &[3, 70, 99_999][..]);
        let mut mask = quorix_query::SelectionMask::new_empty();
        let mut cursor = back.cursor();
        assert!(!cursor.fill(1024, 100_000, &mut mask));
        assert!(cursor.fill(0, 100_000, &mut mask) && mask.is_set(70));
        assert!(cursor.fill(99_328, 100_000, &mut mask) && mask.is_set(99_999 - 99_328));
        let mut dense = quorix_common::FixedBitset::new_empty(64);
        for d in 0..40 {
            dense.set(d);
        }
        assert!(matches!(
            CachedFilter::from_bitset(&Arc::new(dense)),
            CachedFilter::Dense { .. }
        ));
    }

    #[test]
    fn request_cache_enforces_byte_budget_and_tracks_overwrites() {
        let key = |n: u8| RequestCacheKey {
            shard_generations: Vec::new(),
            security_epoch: 0,
            principal_id: String::new(),
            tenant: quorix_common::Tenant::Global,
            body: vec![n],
            query_params: String::new(),
        };
        let mut cache = RequestCache::with_budget(&MemoryBudget::from_total_bytes(
            64 * 1024 * 1024,
            MemoryProfile::Balanced,
        ));
        cache.max_bytes = 200;
        cache.max_entry_bytes = 120;
        cache.insert(key(1), Bytes::from(vec![b'a'; 80]));
        cache.insert(key(2), Bytes::from(vec![b'b'; 80]));
        assert_eq!(cache.bytes, 162);
        cache.insert(key(3), Bytes::from(vec![b'c'; 80]));
        assert!(cache.get(&key(1)).is_none());
        assert!(cache.get(&key(2)).is_some() && cache.get(&key(3)).is_some());
        assert_eq!(cache.bytes, 162);
        // Overwriting adjusts tracked bytes accurately.
        cache.insert(key(3), Bytes::from(vec![b'd'; 40]));
        assert_eq!(cache.bytes, 122);
        // Oversized entry is rejected without disturbing existing entries.
        cache.insert(key(4), Bytes::from(vec![b'x'; 150]));
        assert!(cache.get(&key(4)).is_none());
        assert_eq!(cache.bytes, 122);
    }

    #[test]
    fn filter_cache_evicts_oldest_and_rejects_oversized_entries() {
        use quorix_common::SegmentUlid;
        let key = |n: u8| {
            (
                0_u64,
                SegmentUlid::from_bytes([n; 16]),
                0_u64,
                String::new(),
            )
        };
        let sparse = |n: usize| CachedFilter::Sparse {
            // Sparse ids are strictly ascending by contract.
            ids: (0..n as u32).collect::<Vec<u32>>().into(),
        };
        let mut cache = FilterCache::default();
        let entry_ids = MAX_FILTER_CACHE_BYTES / 4 / 5 * 2; // two entries fit, three do not
        cache.insert(key(1), sparse(entry_ids));
        cache.insert(key(2), sparse(entry_ids));
        cache.insert(key(3), sparse(entry_ids));
        assert!(cache.get(&key(1)).is_none());
        assert!(cache.get(&key(2)).is_some() && cache.get(&key(3)).is_some());
        assert_eq!(cache.bytes, 2 * entry_ids * 4);
        // Oversized entry leaves everything else untouched.
        cache.insert(key(4), sparse(MAX_FILTER_CACHE_BYTES / 4 + 1));
        assert!(cache.get(&key(4)).is_none());
        assert!(cache.get(&key(2)).is_some() && cache.get(&key(3)).is_some());
        assert_eq!(cache.bytes, 2 * entry_ids * 4);
    }

    #[test]
    fn filter_bitset_grows_to_cover_hits_beyond_max_doc() {
        use quorix_common::{BitsetView, SegmentUlid};
        let hits = [quorix_query::SearchHit {
            segment_index: 0,
            segment_ulid: SegmentUlid::from_bytes([2; 16]),
            doc_id: 70,
            score: 0.5,
        }];
        let bits = bitset_from_hits(10, &hits);
        assert!(bits.contains(70));
        assert_eq!(filter_bitset_bytes(&bits), 16);
    }
}
