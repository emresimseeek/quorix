//! Counters of one shard that the statistics endpoints report: what the write, read, search,
//! refresh, flush and merge paths do to the shard. Every counter is a relaxed atomic that the
//! path bumps once per operation; nothing here takes a lock on a hot path. The numbers are read
//! by [`crate::stats_model`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The `stats` groups a search body names. Only a body that has the key is parsed.
pub(crate) fn search_stats_groups(body: &[u8]) -> Vec<String> {
    if !body.windows(7).any(|w| w == b"\"stats\"") {
        return Vec::new();
    }
    let Ok(serde_json::Value::Object(map)) = serde_json::from_slice::<serde_json::Value>(body)
    else {
        return Vec::new();
    };
    match map.get("stats") {
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_str())
            .filter(|s| !s.is_empty() && s.len() <= 256)
            .take(64)
            .map(str::to_owned)
            .collect(),
        _ => Vec::new(),
    }
}

/// Upper bound of the distinct `stats` groups one shard keeps.
const MAX_GROUPS: usize = 1_000;
/// Upper bound of the fields one shard remembers as loaded into field data.
const MAX_FIELDDATA_FIELDS: usize = 4_096;

/// Nanoseconds of a duration, saturating.
pub(crate) fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

pub(crate) fn now_epoch_ms() -> u64 {
    #[cfg(not(miri))]
    {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
    }
    #[cfg(miri)]
    {
        1_700_000_000_000
    }
}

/// Searches of one `stats` group.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct GroupCounters {
    pub query_total: u64,
    pub query_nanos: u64,
    pub query_failed: u64,
    pub fetch_total: u64,
    pub fetch_nanos: u64,
    pub suggest_total: u64,
    pub suggest_nanos: u64,
}

/// Counters of one shard.
#[derive(Default)]
pub(crate) struct ShardCounters {
    pub index_nanos: AtomicU64,
    pub index_failed: AtomicU64,
    pub delete_nanos: AtomicU64,
    pub noop_update: AtomicU64,
    /// Time of the last indexing request, milliseconds since the epoch.
    pub last_index_ms: AtomicU64,
    /// Documents indexed or deleted since the last flush, and the bytes they took in the log.
    pub translog_ops: AtomicU64,
    pub translog_bytes: AtomicU64,
    /// Time of the oldest operation in the log since the last flush; zero when it is empty.
    pub translog_since_ms: AtomicU64,

    pub get_exists: AtomicU64,
    pub get_exists_nanos: AtomicU64,
    pub get_missing: AtomicU64,
    pub get_missing_nanos: AtomicU64,

    pub query_nanos: AtomicU64,
    pub query_failed: AtomicU64,
    pub fetch_total: AtomicU64,
    pub fetch_nanos: AtomicU64,
    pub suggest_total: AtomicU64,
    pub suggest_nanos: AtomicU64,
    pub scroll_total: AtomicU64,
    pub scroll_nanos: AtomicU64,
    pub groups: Mutex<BTreeMap<String, GroupCounters>>,

    pub refresh_nanos: AtomicU64,
    pub warmer_total: AtomicU64,
    pub warmer_nanos: AtomicU64,
    pub flush_nanos: AtomicU64,
    pub flush_periodic: AtomicU64,

    pub merge_total: AtomicU64,
    pub merge_nanos: AtomicU64,
    pub merge_docs: AtomicU64,
    pub merge_bytes: AtomicU64,
    pub merge_current: AtomicU64,
    pub merge_current_docs: AtomicU64,
    pub merge_current_bytes: AtomicU64,

    pub request_cache_hits: AtomicU64,
    pub request_cache_misses: AtomicU64,

    /// Fields a sort, aggregation or script loaded into field data.
    pub fielddata_fields: Mutex<BTreeSet<String>>,
}

impl ShardCounters {
    /// A document was indexed (or created) by the write path.
    pub(crate) fn on_index(&self, took: Duration, log_bytes: u64) {
        self.index_nanos.fetch_add(nanos(took), Ordering::Relaxed);
        self.log_operation(log_bytes);
    }

    /// A batch of `ops` documents with `log_bytes` of source was indexed in `took`.
    pub(crate) fn on_bulk_index(&self, took: Duration, ops: u64, log_bytes: u64) {
        if ops == 0 {
            return;
        }
        self.index_nanos.fetch_add(nanos(took), Ordering::Relaxed);
        self.last_index_ms.store(now_epoch_ms(), Ordering::Relaxed);
        self.translog_bytes.fetch_add(log_bytes, Ordering::Relaxed);
        if self.translog_ops.fetch_add(ops, Ordering::Relaxed) == 0 {
            self.translog_since_ms
                .store(now_epoch_ms(), Ordering::Relaxed);
        }
    }

    /// The engine refused an index operation (a version conflict).
    pub(crate) fn on_index_failed(&self, count: u64) {
        self.index_failed.fetch_add(count, Ordering::Relaxed);
    }

    /// A scroll context of the shard was freed after living for `lifetime`.
    pub(crate) fn on_scroll_freed(&self, lifetime: Duration) {
        self.scroll_total.fetch_add(1, Ordering::Relaxed);
        self.scroll_nanos
            .fetch_add(nanos(lifetime), Ordering::Relaxed);
    }

    /// A document was deleted by the write path.
    pub(crate) fn on_delete(&self, took: Duration, log_bytes: u64) {
        self.delete_nanos.fetch_add(nanos(took), Ordering::Relaxed);
        self.log_operation(log_bytes);
    }

    fn log_operation(&self, log_bytes: u64) {
        let now = now_epoch_ms();
        self.last_index_ms.store(now, Ordering::Relaxed);
        self.translog_bytes.fetch_add(log_bytes, Ordering::Relaxed);
        if self.translog_ops.fetch_add(1, Ordering::Relaxed) == 0 {
            self.translog_since_ms.store(now, Ordering::Relaxed);
        }
    }

    /// A flush wrote the shard to disk: the log of the operations before it is gone.
    pub(crate) fn on_flush(&self, took: Duration) {
        self.flush_nanos.fetch_add(nanos(took), Ordering::Relaxed);
        self.translog_ops.store(0, Ordering::Relaxed);
        self.translog_bytes.store(0, Ordering::Relaxed);
        self.translog_since_ms.store(0, Ordering::Relaxed);
    }

    /// A refresh published what was written; the new readers were warmed.
    pub(crate) fn on_refresh(&self, took: Duration) {
        let n = nanos(took);
        self.refresh_nanos.fetch_add(n, Ordering::Relaxed);
        self.warmer_total.fetch_add(1, Ordering::Relaxed);
        self.warmer_nanos.fetch_add(n, Ordering::Relaxed);
    }

    /// A get found (`exists`) or did not find its document.
    pub(crate) fn on_get(&self, exists: bool, took: Duration) {
        let n = nanos(took);
        if exists {
            self.get_exists.fetch_add(1, Ordering::Relaxed);
            self.get_exists_nanos.fetch_add(n, Ordering::Relaxed);
        } else {
            self.get_missing.fetch_add(1, Ordering::Relaxed);
            self.get_missing_nanos.fetch_add(n, Ordering::Relaxed);
        }
    }

    /// A search ran over the shard and took `took`; `groups` are its `stats` groups.
    pub(crate) fn on_search(&self, took: Duration, failed: bool, fetched: bool, groups: &[String]) {
        let n = nanos(took);
        self.query_nanos.fetch_add(n, Ordering::Relaxed);
        if failed {
            self.query_failed.fetch_add(1, Ordering::Relaxed);
        }
        if fetched {
            self.fetch_total.fetch_add(1, Ordering::Relaxed);
        }
        if groups.is_empty() {
            return;
        }
        let mut map = self.groups.lock().unwrap_or_else(|p| p.into_inner());
        for group in groups {
            if !map.contains_key(group) && map.len() >= MAX_GROUPS {
                continue;
            }
            let entry = map.entry(group.clone()).or_default();
            entry.query_total += 1;
            entry.query_nanos += n;
            if failed {
                entry.query_failed += 1;
            }
            if fetched {
                entry.fetch_total += 1;
            }
        }
    }

    /// The fetch phase of a search that returned hits took `took` on the shard.
    pub(crate) fn on_fetch(&self, took: Duration, groups: &[String]) {
        let n = nanos(took);
        self.fetch_nanos.fetch_add(n, Ordering::Relaxed);
        if groups.is_empty() {
            return;
        }
        let mut map = self.groups.lock().unwrap_or_else(|p| p.into_inner());
        for group in groups {
            if let Some(entry) = map.get_mut(group) {
                entry.fetch_nanos += n;
            }
        }
    }

    /// A suggest section ran over the shard.
    pub(crate) fn on_suggest(&self, took: Duration, groups: &[String]) {
        let n = nanos(took);
        self.suggest_total.fetch_add(1, Ordering::Relaxed);
        self.suggest_nanos.fetch_add(n, Ordering::Relaxed);
        if groups.is_empty() {
            return;
        }
        let mut map = self.groups.lock().unwrap_or_else(|p| p.into_inner());
        for group in groups {
            if !map.contains_key(group) && map.len() >= MAX_GROUPS {
                continue;
            }
            let entry = map.entry(group.clone()).or_default();
            entry.suggest_total += 1;
            entry.suggest_nanos += n;
        }
    }

    /// A merge started over segments holding `docs` live documents and `bytes` bytes.
    pub(crate) fn merge_started(&self, docs: u64, bytes: u64) {
        self.merge_current.fetch_add(1, Ordering::Relaxed);
        self.merge_current_docs.fetch_add(docs, Ordering::Relaxed);
        self.merge_current_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// The merge that [`Self::merge_started`] counted ended; `merged` tells whether it replaced
    /// its segments.
    pub(crate) fn merge_ended(&self, docs: u64, bytes: u64, took: Duration, merged: bool) {
        sub_saturating(&self.merge_current, 1);
        sub_saturating(&self.merge_current_docs, docs);
        sub_saturating(&self.merge_current_bytes, bytes);
        if merged {
            self.merge_total.fetch_add(1, Ordering::Relaxed);
            self.merge_nanos.fetch_add(nanos(took), Ordering::Relaxed);
            self.merge_docs.fetch_add(docs, Ordering::Relaxed);
            self.merge_bytes.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    /// Remembers that `field` was loaded into field data.
    pub(crate) fn note_fielddata(&self, field: &str) {
        let mut set = self
            .fielddata_fields
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if set.len() < MAX_FIELDDATA_FIELDS && !set.contains(field) {
            set.insert(field.to_owned());
        }
    }

    /// Fields that were loaded into field data, sorted.
    pub(crate) fn fielddata_field_names(&self) -> Vec<String> {
        self.fielddata_fields
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .cloned()
            .collect()
    }

    /// Search groups with their counters.
    pub(crate) fn group_snapshot(&self) -> BTreeMap<String, GroupCounters> {
        self.groups
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Age of the oldest operation still in the log, in milliseconds.
    pub(crate) fn translog_age_ms(&self) -> u64 {
        match self.translog_since_ms.load(Ordering::Relaxed) {
            0 => 0,
            since => now_epoch_ms().saturating_sub(since),
        }
    }
}

fn sub_saturating(counter: &AtomicU64, by: u64) {
    let _ = counter.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
        Some(v.saturating_sub(by))
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flush_empties_the_log_and_a_write_fills_it() {
        let counters = ShardCounters::default();
        counters.on_index(Duration::from_millis(2), 100);
        counters.on_delete(Duration::from_millis(1), 50);
        assert_eq!(counters.translog_ops.load(Ordering::Relaxed), 2);
        assert_eq!(counters.translog_bytes.load(Ordering::Relaxed), 150);
        counters.on_flush(Duration::from_millis(3));
        assert_eq!(counters.translog_ops.load(Ordering::Relaxed), 0);
        assert_eq!(counters.translog_bytes.load(Ordering::Relaxed), 0);
        assert_eq!(counters.translog_age_ms(), 0);
    }

    #[test]
    fn groups_are_counted_per_name_and_bounded() {
        let counters = ShardCounters::default();
        let groups = vec!["a".to_owned(), "b".to_owned()];
        counters.on_search(Duration::from_millis(5), false, true, &groups);
        counters.on_search(Duration::from_millis(5), true, false, &groups[..1]);
        let seen = counters.group_snapshot();
        assert_eq!(seen["a"].query_total, 2);
        assert_eq!(seen["a"].query_failed, 1);
        assert_eq!(seen["a"].fetch_total, 1);
        assert_eq!(seen["b"].query_total, 1);
        for i in 0..(MAX_GROUPS + 10) {
            counters.on_search(Duration::ZERO, false, false, &[format!("g{i}")]);
        }
        assert!(counters.group_snapshot().len() <= MAX_GROUPS);
    }

    #[test]
    fn fetch_time_is_added_to_the_shard_and_its_groups() {
        let counters = ShardCounters::default();
        let groups = vec!["a".to_owned()];
        counters.on_search(Duration::ZERO, false, true, &groups);
        counters.on_fetch(Duration::from_millis(3), &groups);
        counters.on_fetch(Duration::from_millis(4), &["unknown".to_owned()]);
        assert_eq!(counters.fetch_nanos.load(Ordering::Relaxed), 7_000_000);
        let seen = counters.group_snapshot();
        assert_eq!(seen["a"].fetch_nanos, 3_000_000);
        assert!(!seen.contains_key("unknown"));
    }

    #[test]
    fn bulk_time_failures_and_freed_scrolls_are_counted() {
        let counters = ShardCounters::default();
        counters.on_bulk_index(Duration::from_millis(5), 3, 30);
        counters.on_bulk_index(Duration::from_millis(5), 0, 0);
        counters.on_index_failed(2);
        counters.on_scroll_freed(Duration::from_millis(7));
        assert_eq!(counters.index_nanos.load(Ordering::Relaxed), 5_000_000);
        assert_eq!(counters.translog_ops.load(Ordering::Relaxed), 3);
        assert_eq!(counters.translog_bytes.load(Ordering::Relaxed), 30);
        assert_eq!(counters.index_failed.load(Ordering::Relaxed), 2);
        assert_eq!(counters.scroll_total.load(Ordering::Relaxed), 1);
        assert_eq!(counters.scroll_nanos.load(Ordering::Relaxed), 7_000_000);
    }

    #[test]
    fn a_merge_moves_from_current_to_total() {
        let counters = ShardCounters::default();
        counters.merge_started(10, 4096);
        assert_eq!(counters.merge_current.load(Ordering::Relaxed), 1);
        counters.merge_ended(10, 4096, Duration::from_millis(7), true);
        assert_eq!(counters.merge_current.load(Ordering::Relaxed), 0);
        assert_eq!(counters.merge_total.load(Ordering::Relaxed), 1);
        assert_eq!(counters.merge_docs.load(Ordering::Relaxed), 10);
        counters.merge_started(1, 1);
        counters.merge_ended(1, 1, Duration::ZERO, false);
        assert_eq!(counters.merge_total.load(Ordering::Relaxed), 1);
    }
}
