use super::*;

/// Default `index.search.idle.after`.
pub(super) const DEFAULT_SEARCH_IDLE_AFTER_MS: u64 = 30_000;

/// Default `index.gc_deletes` (60 s).
pub(super) const DEFAULT_GC_DELETES_MS: u64 = 60_000;

/// A search-idle shard stops deferring its periodic refresh once this many unrefreshed documents
/// are tracked (their sources and version entries stay in memory until a refresh publishes them).
pub(super) const IDLE_DEFER_MAX_PENDING_DOCS: usize = 65_536;

/// ... or once the sources of those documents add up to this many bytes.
pub(super) const IDLE_DEFER_MAX_PENDING_BYTES: usize = 32 * 1024 * 1024;

/// ... or once this many deletes are unpublished (their tombstones and pending live-doc updates
/// are held until a refresh applies them).
pub(super) const IDLE_DEFER_MAX_UNREFRESHED_DELETES: usize = 65_536;

/// A search-idle shard publishes its buffered writes after this long without any write, so the
/// memory they hold is released even if no search ever arrives.
pub(super) const IDLE_DEFER_QUIESCENCE_MS: u64 = 5_000;

/// Parses `index.gc_deletes`: a time value, or `-1` (OpenSearch's minimum), which retains
/// nothing and is treated like `0`.
pub(super) fn parse_gc_deletes_ms(raw: &str) -> QuorixResult<u64> {
    parse_time_value_ms("index.gc_deletes", raw)
}

/// Returns `index.gc_deletes` in milliseconds for a shard whose settings are `settings`.
pub(super) fn effective_gc_deletes_ms(settings: &IndexSettings) -> u64 {
    settings
        .extra
        .get("index.gc_deletes")
        .or_else(|| settings.extra.get("gc_deletes"))
        .and_then(|raw| parse_gc_deletes_ms(raw).ok())
        .unwrap_or(DEFAULT_GC_DELETES_MS)
}

/// Returns `index.search.idle.after` in milliseconds for a shard whose settings are `settings`,
/// or `u64::MAX` when the shard never becomes search idle because `index.refresh_interval` is
/// set explicitly.
pub(super) fn effective_search_idle_after_ms(settings: &IndexSettings) -> u64 {
    if settings
        .extra
        .contains_key("__quorix_refresh_interval_explicit")
    {
        return u64::MAX;
    }
    settings
        .extra
        .get("index.search.idle.after")
        .or_else(|| settings.extra.get("search.idle.after"))
        .and_then(|raw| parse_time_value_ms("index.search.idle.after", raw).ok())
        .unwrap_or(DEFAULT_SEARCH_IDLE_AFTER_MS)
}

/// Whether the periodic refresh of a search-idle shard is still deferred to the next search. The
/// shard holds `pending_docs` unrefreshed documents with `pending_bytes` of source and
/// `unrefreshed_deletes` unpublished deletes, and saw no write for `quiet_ms`.
pub(super) fn defer_idle_refresh(
    pending_docs: usize,
    pending_bytes: usize,
    unrefreshed_deletes: usize,
    quiet_ms: u64,
) -> bool {
    pending_docs < IDLE_DEFER_MAX_PENDING_DOCS
        && pending_bytes < IDLE_DEFER_MAX_PENDING_BYTES
        && unrefreshed_deletes < IDLE_DEFER_MAX_UNREFRESHED_DELETES
        && quiet_ms < IDLE_DEFER_QUIESCENCE_MS
}

/// Whether a shard last searched at `last_search_ms` is search idle at `now_ms`.
pub(super) fn is_search_idle(now_ms: u64, last_search_ms: u64, idle_after_ms: u64) -> bool {
    idle_after_ms != u64::MAX && now_ms.saturating_sub(last_search_ms) >= idle_after_ms
}

pub(super) fn parse_refresh_interval_setting(raw: &str) -> QuorixResult<u64> {
    crate::setting_values::parse_time_ms("index.refresh_interval", raw)
        .map(|v| v.unwrap_or(u64::MAX))
}

/// Parses `refresh_interval` as 1.0.2 did for stored templates/snapshots/resized indices:
/// bare integers like `"5"` are milliseconds and unparseable values are ignored.
pub(super) fn parse_refresh_interval_legacy(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s == "-1" {
        return Some(u64::MAX);
    }
    let parse_num = |text: &str, mult: u64| {
        text.trim()
            .parse::<u64>()
            .ok()
            .map(|v| v.saturating_mul(mult))
    };
    if let Some(num) = s.strip_suffix("ms") {
        return parse_num(num, 1);
    }
    if let Some(num) = s.strip_suffix('s') {
        return parse_num(num, 1_000);
    }
    if let Some(num) = s.strip_suffix('m') {
        return parse_num(num, 60_000);
    }
    if let Some(num) = s.strip_suffix('h') {
        return parse_num(num, 3_600_000);
    }
    parse_num(s, 1)
}

impl SingleNodeEngine {
    /// Refreshes every dirty index whose `index.refresh_interval` has elapsed.
    ///
    /// Indices with `refresh_interval` set to `-1` (`u64::MAX`) or `0` are skipped. A shard that
    /// has no explicit `refresh_interval` and received no search for `index.search.idle.after`
    /// (default 30 s) is search idle: its periodic refresh is skipped and the next search
    /// refreshes it first, unless the shard holds [`IDLE_DEFER_MAX_PENDING_DOCS`] unrefreshed
    /// documents (or [`IDLE_DEFER_MAX_PENDING_BYTES`] of their source, or
    /// [`IDLE_DEFER_MAX_UNREFRESHED_DELETES`] unpublished deletes) or saw no write for [`IDLE_DEFER_QUIESCENCE_MS`]. Returns the number of indices
    /// refreshed.
    pub fn refresh_due_indices(&self) -> QuorixResult<usize> {
        let shards: Vec<Arc<IndexShard>> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
            .cloned()
            .collect();
        let mut refreshed = 0usize;
        for shard in shards {
            // Delete tombstones keep ageing whether or not the shard has something to publish
            // (an index with `refresh_interval: -1` never refreshes by itself). The pool only
            // forgets the deletes that no still-buffered document depends on.
            shard
                .pool
                .prune_deleted(shard.gc_deletes_ms.load(Ordering::Acquire));
            if !shard.has_unrefreshed_writes.load(Ordering::Acquire) {
                continue;
            }
            let Some(refresh_guard) = shard.try_lock_refresh() else {
                // Another refresh is already running on this shard; skip so sibling shards do
                // not stall behind it.
                continue;
            };
            let should_refresh = {
                let state = Self::lock(&shard);
                let interval_ms = state.metadata.settings.refresh_interval_ms;
                if interval_ms == 0
                    || interval_ms == u64::MAX
                    || state.last_refresh_at.elapsed() < Duration::from_millis(interval_ms)
                    || crate::indices_ops::check_not_closed(&state.metadata).is_err()
                {
                    false
                } else {
                    let now = monotonic_ms();
                    if is_search_idle(
                        now,
                        shard.last_search_ms.load(Ordering::Acquire),
                        shard.search_idle_after_ms.load(Ordering::Acquire),
                    ) {
                        // Nobody searches this shard: the writes stay buffered until the next search
                        // refreshes them (see `prepare_shard_for_search`), as long as the unrefreshed
                        // state is small and writes keep arriving.
                        let writes = shard
                            .index_total
                            .load(Ordering::Relaxed)
                            .wrapping_add(shard.delete_total.load(Ordering::Relaxed));
                        if shard.idle_writes_seen.swap(writes, Ordering::AcqRel) != writes {
                            shard.idle_quiet_since_ms.store(now, Ordering::Release);
                        }
                        let quiet_ms =
                            now.saturating_sub(shard.idle_quiet_since_ms.load(Ordering::Acquire));
                        let unrefreshed_deletes = shard
                            .delete_total
                            .load(Ordering::Relaxed)
                            .wrapping_sub(shard.deletes_at_last_refresh.load(Ordering::Relaxed));
                        let unreg = state.sink.unregistered_segments();
                        let unreg_docs: usize =
                            unreg.iter().map(|&(_, docs, _)| docs as usize).sum();
                        let unreg_bytes: usize = unreg
                            .iter()
                            .map(|&(_, _, bytes)| usize::try_from(bytes).unwrap_or(usize::MAX))
                            .sum();
                        let (pool_docs, pool_bytes) = shard.pool.unflushed_docs_and_bytes();
                        let pending_bytes: usize = state
                            .pending
                            .values()
                            .map(|doc| doc.source.len())
                            .sum::<usize>()
                            .max(pool_bytes)
                            .saturating_add(unreg_bytes);
                        if defer_idle_refresh(
                            state
                                .pending
                                .len()
                                .max(pool_docs)
                                .saturating_add(unreg_docs),
                            pending_bytes,
                            usize::try_from(unrefreshed_deletes).unwrap_or(usize::MAX),
                            quiet_ms,
                        ) {
                            shard.idle_refresh_pending.store(true, Ordering::Release);
                            false
                        } else {
                            true
                        }
                    } else {
                        true
                    }
                }
            };
            if !should_refresh {
                continue;
            }
            let needs_compaction = Self::run_refresh_with_guard(
                &shard,
                &refresh_guard,
                self.persistence.as_deref(),
                false,
            )?;
            refreshed += 1;
            if needs_compaction {
                self.maybe_spawn_background_compaction(&shard);
            }
        }
        Ok(refreshed)
    }

    /// Marks `shard` as searched and, when it is search idle with unrefreshed writes, refreshes it
    /// so the search sees every write acknowledged before it.
    ///
    /// A shard is search idle when `index.refresh_interval` is not set explicitly and no search
    /// reached it for `index.search.idle.after`. While it is, the periodic refresh leaves writes
    /// buffered and flags the shard; any search that finds the flag (or the idle time) refreshes
    /// under the shard lock, so concurrent searches wait for that refresh instead of reading a
    /// stale snapshot.
    pub(crate) fn prepare_shard_for_search(&self, shard: &Arc<IndexShard>) -> QuorixResult<()> {
        let now = monotonic_ms();
        let last_search = shard.last_search_ms.fetch_max(now, Ordering::AcqRel);
        if !shard.has_unrefreshed_writes.load(Ordering::Acquire) {
            return Ok(());
        }
        let idle_after = shard.search_idle_after_ms.load(Ordering::Acquire);
        if idle_after == u64::MAX
            || !(shard.idle_refresh_pending.load(Ordering::Acquire)
                || is_search_idle(now, last_search, idle_after))
        {
            return Ok(());
        }
        shard.idle_refresh_pending.store(true, Ordering::Release);
        let needs_compaction = {
            let refresh_guard = shard.lock_refresh();
            let should_refresh = {
                let state = Self::lock(shard);
                let run = shard.has_unrefreshed_writes.load(Ordering::Acquire)
                    && crate::indices_ops::check_not_closed(&state.metadata).is_ok();
                if !run {
                    shard.idle_refresh_pending.store(false, Ordering::Release);
                }
                run
            };
            if should_refresh {
                let needs = Self::run_refresh_with_guard(
                    shard,
                    &refresh_guard,
                    self.persistence.as_deref(),
                    false,
                )?;
                shard.idle_refresh_pending.store(false, Ordering::Release);
                needs
            } else {
                false
            }
        };
        if needs_compaction {
            self.maybe_spawn_background_compaction(shard);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_values_parse_with_units_only() {
        let parse = |raw: &str| parse_time_value_ms("index.search.idle.after", raw);
        assert_eq!(parse("30s").expect("30s"), 30_000);
        assert_eq!(parse("500ms").expect("500ms"), 500);
        assert_eq!(parse("2m").expect("2m"), 120_000);
        assert_eq!(parse("1h").expect("1h"), 3_600_000);
        assert_eq!(parse("1d").expect("1d"), 86_400_000);
        assert_eq!(parse("0").expect("0"), 0);
        assert!(parse("30").is_err());
        assert!(parse("-1").is_err());
        assert!(parse("banana").is_err());
        assert!(parse("").is_err());
    }

    #[test]
    fn gc_deletes_defaults_to_sixty_seconds_and_accepts_time_values() {
        let mut settings = IndexSettings::new(1, 0);
        assert_eq!(effective_gc_deletes_ms(&settings), 60_000);
        settings
            .extra
            .insert("index.gc_deletes".to_owned(), "5m".to_owned());
        assert_eq!(effective_gc_deletes_ms(&settings), 300_000);
        settings
            .extra
            .insert("index.gc_deletes".to_owned(), "-1".to_owned());
        assert_eq!(effective_gc_deletes_ms(&settings), 0);
        assert_eq!(parse_gc_deletes_ms("0").expect("0"), 0);
        assert!(parse_gc_deletes_ms("-5s").is_err());
        assert!(parse_gc_deletes_ms("60").is_err());
        assert!(parse_gc_deletes_ms("soon").is_err());
    }

    #[test]
    fn search_idle_requires_an_idle_period_and_no_explicit_interval() {
        assert!(!is_search_idle(10_000, 0, 30_000));
        assert!(is_search_idle(30_000, 0, 30_000));
        assert!(is_search_idle(5, 5, 0));
        assert!(!is_search_idle(u64::MAX - 1, 0, u64::MAX));

        let mut settings = IndexSettings::new(1, 0);
        assert_eq!(
            effective_search_idle_after_ms(&settings),
            DEFAULT_SEARCH_IDLE_AFTER_MS
        );
        settings
            .extra
            .insert("index.search.idle.after".to_owned(), "5s".to_owned());
        assert_eq!(effective_search_idle_after_ms(&settings), 5_000);
        settings.extra.insert(
            "__quorix_refresh_interval_explicit".to_owned(),
            "true".to_owned(),
        );
        assert_eq!(effective_search_idle_after_ms(&settings), u64::MAX);
    }

    #[test]
    fn idle_deferral_is_bounded_by_pending_state_and_write_quiescence() {
        assert!(defer_idle_refresh(1, 1, 0, 0));
        assert!(defer_idle_refresh(
            IDLE_DEFER_MAX_PENDING_DOCS - 1,
            IDLE_DEFER_MAX_PENDING_BYTES - 1,
            IDLE_DEFER_MAX_UNREFRESHED_DELETES - 1,
            IDLE_DEFER_QUIESCENCE_MS - 1
        ));
        assert!(!defer_idle_refresh(IDLE_DEFER_MAX_PENDING_DOCS, 0, 0, 0));
        assert!(!defer_idle_refresh(1, IDLE_DEFER_MAX_PENDING_BYTES, 0, 0));
        assert!(!defer_idle_refresh(
            0,
            0,
            IDLE_DEFER_MAX_UNREFRESHED_DELETES,
            0
        ));
        assert!(!defer_idle_refresh(1, 1, 0, IDLE_DEFER_QUIESCENCE_MS));
    }

    #[test]
    fn idle_shard_refreshes_before_the_next_search_sees_its_writes() {
        let engine = engine();
        engine
            .create_index(
                "idle",
                br#"{"settings":{"index":{"search":{"idle":{"after":"0ms"}}}}}"#,
            )
            .expect("create");
        let shard = engine.shard("idle").expect("shard");
        assert_eq!(shard.search_idle_after_ms.load(Ordering::Acquire), 0);
        engine
            .index_doc("idle", Some("1"), br#"{"n":1}"#, &WriteOptions::default())
            .expect("index");

        // The periodic tick leaves the buffered write alone and flags the shard.
        SingleNodeEngine::lock(&shard).last_refresh_at = Instant::now() - Duration::from_secs(5);
        assert_eq!(engine.refresh_due_indices().expect("tick"), 0);
        assert!(shard.has_unrefreshed_writes.load(Ordering::Acquire));
        assert!(shard.idle_refresh_pending.load(Ordering::Acquire));
        assert_eq!(shard.refresh_total.load(Ordering::Relaxed), 0);

        // The search refreshes first and sees the write.
        assert_eq!(count_hits(&engine, "idle", r#"{"match_all":{}}"#), 1);
        assert!(!shard.has_unrefreshed_writes.load(Ordering::Acquire));
        assert!(!shard.idle_refresh_pending.load(Ordering::Acquire));
        assert_eq!(shard.refresh_total.load(Ordering::Relaxed), 1);

        // A write made after the idle refresh is picked up by the next search again.
        engine
            .index_doc("idle", Some("2"), br#"{"n":2}"#, &WriteOptions::default())
            .expect("index");
        assert_eq!(count_hits(&engine, "idle", r#"{"match_all":{}}"#), 2);
    }

    #[test]
    fn explicit_refresh_interval_disables_search_idle_skipping() {
        let engine = engine();
        engine
            .create_index(
                "explicit",
                br#"{"settings":{"index":{"refresh_interval":"1s","search":{"idle":{"after":"0ms"}}}}}"#,
            )
            .expect("create");
        let shard = engine.shard("explicit").expect("shard");
        assert_eq!(shard.search_idle_after_ms.load(Ordering::Acquire), u64::MAX);
        engine
            .index_doc(
                "explicit",
                Some("1"),
                br#"{"n":1}"#,
                &WriteOptions::default(),
            )
            .expect("index");

        // No refresh on search: the write stays invisible until the interval elapses.
        assert_eq!(count_hits(&engine, "explicit", r#"{"match_all":{}}"#), 0);
        SingleNodeEngine::lock(&shard).last_refresh_at = Instant::now() - Duration::from_secs(5);
        assert_eq!(engine.refresh_due_indices().expect("tick"), 1);
        assert_eq!(count_hits(&engine, "explicit", r#"{"match_all":{}}"#), 1);
    }

    #[test]
    fn active_shard_keeps_its_periodic_refresh() {
        let engine = engine();
        // A long idle period keeps the shard active however long the test thread is stopped.
        engine
            .create_index(
                "busy",
                br#"{"settings":{"index":{"search":{"idle":{"after":"365d"}}}}}"#,
            )
            .expect("create");
        let shard = engine.shard("busy").expect("shard");
        engine
            .index_doc("busy", Some("1"), br#"{"n":1}"#, &WriteOptions::default())
            .expect("index");
        // Searched just now, so the idle period has not elapsed.
        assert_eq!(count_hits(&engine, "busy", r#"{"match_all":{}}"#), 0);
        SingleNodeEngine::lock(&shard).last_refresh_at = Instant::now() - Duration::from_secs(5);
        assert_eq!(engine.refresh_due_indices().expect("tick"), 1);
        assert_eq!(count_hits(&engine, "busy", r#"{"match_all":{}}"#), 1);
    }

    #[test]
    fn search_idle_after_setting_is_validated_and_applied_dynamically() {
        let engine = engine();
        engine.create_index("dyn", b"").expect("create");
        let shard = engine.shard("dyn").expect("shard");
        assert_eq!(
            shard.search_idle_after_ms.load(Ordering::Acquire),
            DEFAULT_SEARCH_IDLE_AFTER_MS
        );
        assert!(
            engine
                .update_settings(
                    "dyn",
                    IndexSettingsUpdate::default().set_extra("search.idle.after", "banana"),
                )
                .is_err()
        );
        engine
            .update_settings(
                "dyn",
                IndexSettingsUpdate::default().set_extra("search.idle.after", "7s"),
            )
            .expect("update");
        assert_eq!(shard.search_idle_after_ms.load(Ordering::Acquire), 7_000);
        assert!(
            engine
                .create_index(
                    "bad",
                    br#"{"settings":{"index.search.idle.after":"banana"}}"#
                )
                .is_err()
        );
    }

    #[test]
    fn prepare_shard_for_search_keeps_idle_refresh_pending_on_error() {
        let recorder = CoverageRecorder::new(false);
        let engine = coverage_engine(&recorder);
        engine
            .index_doc(
                "idle-err",
                Some("a"),
                br#"{"n":1}"#,
                &WriteOptions::default(),
            )
            .expect("index a");
        let shard = engine.shard("idle-err").expect("shard");
        shard.search_idle_after_ms.store(0, Ordering::Release);
        shard.has_unrefreshed_writes.store(true, Ordering::Release);
        shard.idle_refresh_pending.store(true, Ordering::Release);
        recorder
            .fail_flushed
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(engine.prepare_shard_for_search(&shard).is_err());
        assert!(
            shard.idle_refresh_pending.load(Ordering::Acquire),
            "failed refresh must leave idle_refresh_pending set"
        );
    }
}
