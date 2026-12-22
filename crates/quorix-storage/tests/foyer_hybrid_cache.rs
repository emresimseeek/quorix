//! Integration tests for Quorix's `foyer` S3-FIFO hybrid RAM+NVMe cache.

// Not under Miri: the cache uses real files and wall-clock time.
#![cfg(not(miri))]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use quorix_common::{MemoryBudget, MemoryProfile, SegmentUlid};
use quorix_storage::{
    AdmissionConfig, CacheClearTarget, FilterCacheConfig, FilterCacheKey, QuorixHybridCache,
    QuorixHybridCacheConfig, RequestCacheConfig, RequestCacheKey, SegmentFilterCache,
    ShardRequestCache, hash_index_name,
};
use roaring::RoaringBitmap;

struct TempCacheDir {
    path: PathBuf,
}

impl TempCacheDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "quorix-foyer-test-{label}-{}-{nanos}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create temp cache dir");
        Self { path }
    }
}

impl Drop for TempCacheDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn make_bitmap(base: u32, count: u32, step: u32) -> RoaringBitmap {
    let mut bm = RoaringBitmap::new();
    for i in 0..count {
        bm.insert(base + i * step);
    }
    bm
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn segment_filter_cache_frequency_admission_and_speedup() {
    let cfg = FilterCacheConfig::ram_only("filter-test-freq", 2 * 1024 * 1024)
        .with_admission(AdmissionConfig::default().with_min_hits(2));
    let cache = SegmentFilterCache::open(cfg)
        .await
        .expect("open segment filter cache");

    let seg = SegmentUlid::from_bytes([0x11; 16]);

    // 1. One-off scan queries MUST be rejected on first sight and never pollute S3-FIFO.
    for q in 1000..1064u64 {
        let key = FilterCacheKey::new(seg, q, 1);
        let bm = make_bitmap(q as u32, 32, 3);
        let admitted = cache
            .record_and_insert(key, &bm)
            .expect("record one-off scan");
        assert!(!admitted, "one-off scan query {q} must not be admitted");
        assert!(!cache.contains_in_memory(&key));
        assert_eq!(cache.get(&key).await.expect("get rejected"), None);
    }
    assert_eq!(cache.admission_rejections(), 64);
    assert_eq!(cache.admission_acceptances(), 0);
    assert_eq!(cache.stats().admissions, 0);

    // 2. Repeated filter query is admitted on its 2nd occurrence with exact RoaringBitmap parity.
    let hot_key = FilterCacheKey::new(seg, 0xCAFE_BABE, 7);
    let expected = make_bitmap(0, 5_000, 3);

    let first = cache
        .get_or_compute(hot_key, || Ok(expected.clone()))
        .await
        .expect("first hot get_or_compute");
    assert_eq!(first, expected);
    assert_eq!(
        cache.get(&hot_key).await.expect("still absent after 1st"),
        None
    );

    let second = cache
        .get_or_compute(hot_key, || Ok(expected.clone()))
        .await
        .expect("second hot get_or_compute");
    assert_eq!(second, expected);
    assert!(cache.contains_in_memory(&hot_key));

    let cached = cache
        .get(&hot_key)
        .await
        .expect("get admitted bitmap")
        .expect("must hit after 2nd access");
    assert_eq!(cached, expected);

    // 3. Repeated filter lookup achieves >= 5x speedup over uncached filter evaluation.
    let uncached_eval = || {
        std::thread::sleep(Duration::from_millis(2));
        Ok(expected.clone())
    };
    let t_uncached = Instant::now();
    for _ in 0..5 {
        let bm = uncached_eval().expect("uncached eval");
        assert_eq!(bm.len(), expected.len());
    }
    let uncached_elapsed = t_uncached.elapsed();

    let t_cached = Instant::now();
    for _ in 0..5 {
        let bm = cache
            .get_or_compute(hot_key, uncached_eval)
            .await
            .expect("cached eval");
        assert_eq!(bm.len(), expected.len());
    }
    let cached_elapsed = t_cached.elapsed();

    let speedup = uncached_elapsed.as_secs_f64() / cached_elapsed.as_secs_f64().max(1e-9);
    eprintln!(
        "SegmentFilterCache speedup: uncached={uncached_elapsed:?} cached={cached_elapsed:?} ({speedup:.1}x)"
    );
    assert!(
        speedup >= 5.0,
        "expected >= 5x filter cache speedup, got {speedup:.2}x (uncached={uncached_elapsed:?}, cached={cached_elapsed:?})"
    );

    cache.close().await.expect("close cache");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn segment_filter_cache_invalidate_segment_zero_stale_reads() {
    let cfg = FilterCacheConfig::ram_only("filter-test-inv", 2 * 1024 * 1024)
        .with_admission(AdmissionConfig::default().with_min_hits(1));
    let cache = SegmentFilterCache::open(cfg)
        .await
        .expect("open segment filter cache");

    let seg_drop = SegmentUlid::from_bytes([0xAA; 16]);
    let seg_keep = SegmentUlid::from_bytes([0xBB; 16]);

    let key_d1 = FilterCacheKey::new(seg_drop, 1, 1);
    let key_d2 = FilterCacheKey::new(seg_drop, 2, 1);
    let key_keep = FilterCacheKey::new(seg_keep, 1, 1);

    let bm_d1 = make_bitmap(10, 100, 2);
    let bm_d2 = make_bitmap(20, 100, 3);
    let bm_keep = make_bitmap(30, 100, 5);

    cache
        .insert_unconditional(key_d1, &bm_d1)
        .expect("insert d1");
    cache
        .insert_unconditional(key_d2, &bm_d2)
        .expect("insert d2");
    cache
        .insert_unconditional(key_keep, &bm_keep)
        .expect("insert keep");

    assert_eq!(cache.get(&key_d1).await.unwrap(), Some(bm_d1));
    assert_eq!(cache.get(&key_d2).await.unwrap(), Some(bm_d2));
    assert_eq!(cache.get(&key_keep).await.unwrap(), Some(bm_keep.clone()));

    let removed = cache.invalidate_segment(seg_drop);
    assert_eq!(removed, 2);
    assert_eq!(cache.get(&key_d1).await.unwrap(), None);
    assert_eq!(cache.get(&key_d2).await.unwrap(), None);
    assert_eq!(cache.get(&key_keep).await.unwrap(), Some(bm_keep));
    assert!(cache.stats().invalidations >= 2);

    cache.close().await.expect("close cache");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shard_request_cache_speedup_refresh_immunity_security_and_clear() {
    let cfg = RequestCacheConfig::ram_only("req-test", 2 * 1024 * 1024);
    let cache = ShardRequestCache::open(cfg)
        .await
        .expect("open shard request cache");

    let idx_logs = hash_index_name("logs-2026");
    let idx_other = hash_index_name("metrics-2026");
    let key_g1_user_a = RequestCacheKey::new(idx_logs, 0, 1, 100, 999);
    let key_g2_user_a = RequestCacheKey::new(idx_logs, 0, 2, 100, 999);
    let key_g1_user_b = RequestCacheKey::new(idx_logs, 0, 1, 200, 999);
    let key_other_idx = RequestCacheKey::new(idx_other, 0, 1, 100, 999);

    let payload_g1_a =
        br#"{"hits":{"total":{"value":10}},"aggregations":{"c":{"value":10}}}"#.to_vec();
    let payload_g2_a =
        br#"{"hits":{"total":{"value":25}},"aggregations":{"c":{"value":25}}}"#.to_vec();
    let payload_g1_b =
        br#"{"hits":{"total":{"value":3}},"aggregations":{"c":{"value":3}}}"#.to_vec();
    let payload_other = br#"{"hits":{"total":{"value":77}}}"#.to_vec();

    // Populate generation 1 for user A, user B, and another index.
    let miss_res = cache
        .get_or_compute(key_g1_user_a, || Ok(payload_g1_a.clone()))
        .await
        .unwrap();
    assert_eq!(miss_res, payload_g1_a);
    cache.insert(key_g1_user_b, payload_g1_b.clone());
    cache.insert(key_other_idx, payload_other.clone());

    // Security isolation check.
    assert_eq!(
        cache.get(&key_g1_user_a).await.unwrap(),
        Some(payload_g1_a.clone())
    );
    assert_eq!(
        cache.get(&key_g1_user_b).await.unwrap(),
        Some(payload_g1_b.clone())
    );

    // 100% stale-read immunity after _refresh (commit_gen 1 -> 2).
    assert_eq!(cache.get(&key_g2_user_a).await.unwrap(), None);
    cache.insert(key_g2_user_a, payload_g2_a.clone());
    assert_eq!(
        cache.get(&key_g2_user_a).await.unwrap(),
        Some(payload_g2_a.clone())
    );

    // >= 5x speedup on repeated size=0 request cache hits.
    let uncached_agg = || {
        std::thread::sleep(Duration::from_millis(2));
        Ok(payload_g2_a.clone())
    };
    let t_uncached = Instant::now();
    for _ in 0..5 {
        let out = uncached_agg().unwrap();
        assert_eq!(out, payload_g2_a);
    }
    let uncached_elapsed = t_uncached.elapsed();

    let t_cached = Instant::now();
    for _ in 0..5 {
        let out = cache
            .get_or_compute(key_g2_user_a, uncached_agg)
            .await
            .unwrap();
        assert_eq!(out, payload_g2_a);
    }
    let cached_elapsed = t_cached.elapsed();
    let speedup = uncached_elapsed.as_secs_f64() / cached_elapsed.as_secs_f64().max(1e-9);
    eprintln!(
        "ShardRequestCache speedup: uncached={uncached_elapsed:?} cached={cached_elapsed:?} ({speedup:.1}x)"
    );
    assert!(
        speedup >= 5.0,
        "expected >= 5x request cache speedup, got {speedup:.2}x"
    );

    // Clear target with request == false is a no-op.
    assert_eq!(
        cache
            .clear(&CacheClearTarget::query_only(Some(idx_logs)))
            .await
            .unwrap(),
        0
    );
    assert_eq!(cache.get(&key_g2_user_a).await.unwrap(), Some(payload_g2_a));

    // Per-index clear invalidates only idx_logs, leaving idx_other untouched.
    let cleared = cache
        .clear(&CacheClearTarget::request_only(Some(idx_logs)))
        .await
        .unwrap();
    assert!(cleared >= 3);
    assert_eq!(cache.get(&key_g1_user_a).await.unwrap(), None);
    assert_eq!(cache.get(&key_g2_user_a).await.unwrap(), None);
    assert_eq!(cache.get(&key_g1_user_b).await.unwrap(), None);
    assert_eq!(
        cache.get(&key_other_idx).await.unwrap(),
        Some(payload_other)
    );

    // Global clear invalidates remaining indices.
    let _ = cache.clear(&CacheClearTarget::all()).await.unwrap();
    assert_eq!(cache.get(&key_other_idx).await.unwrap(), None);

    cache.close().await.expect("close cache");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hybrid_cache_2x_ram_pressure_spills_to_nvme_and_bounds_ram() {
    let tmp = TempCacheDir::new("2x-spill");
    let ram_budget = 256 * 1024; // 256 KiB RAM ceiling
    let disk_budget = 4 * 1024 * 1024; // 4 MiB NVMe spill dir

    let cfg = QuorixHybridCacheConfig::ram_only("hybrid-spill-test", ram_budget)
        .with_shards(1) // single shard for strict capacity accounting in test
        .with_disk_spill(tmp.path.clone(), disk_budget);

    let cache: QuorixHybridCache<u64, Vec<u8>> = QuorixHybridCache::open(cfg)
        .await
        .expect("open hybrid RAM+NVMe cache");
    assert!(cache.is_disk_spill_enabled());

    // Insert 64 entries x 8 KiB = 512 KiB (2x the 256 KiB RAM ceiling).
    let entry_size = 8 * 1024;
    let entry_count = 64u64;
    let make_payload = |k: u64| -> Vec<u8> {
        let mut buf = vec![(k & 0xFF) as u8; entry_size];
        buf[0..8].copy_from_slice(&k.to_le_bytes());
        buf
    };

    for k in 0..entry_count {
        cache.insert(k, make_payload(k));
        // Touch a small hot set repeatedly so S3-FIFO promotes them to the main queue.
        if k % 4 == 0 && k >= 4 {
            let _ = cache.get(&0).await.unwrap();
            let _ = cache.get(&1).await.unwrap();
        }
    }

    // Flush evicted entries to the NVMe block engine.
    cache.wait_storage().await;

    let ram_used = cache.estimated_memory_bytes();
    let stats = cache.stats();
    eprintln!(
        "Hybrid 2x spill stats: ram_used={ram_used} ram_budget={ram_budget} evictions={} admissions={} hits={} misses={}",
        stats.evictions, stats.admissions, stats.hits, stats.misses
    );

    assert!(stats.disk_spill_enabled);
    assert_eq!(stats.admissions, entry_count);
    assert!(
        ram_used <= ram_budget as u64,
        "RAM usage ({ram_used}) exceeded configured ceiling ({ram_budget})"
    );
    assert!(
        stats.evictions > 0,
        "expected S3-FIFO evictions under 2x RAM pressure"
    );

    // Count entries still resident in RAM vs spilled to NVMe disk.
    let mut in_ram = 0usize;
    let mut spilled_reloaded = 0usize;
    for k in 0..entry_count {
        let expected = make_payload(k);
        let was_in_ram = cache.contains_in_memory(&k);
        let got = cache
            .get(&k)
            .await
            .expect("hybrid get")
            .expect("entry must be served from RAM or NVMe disk spill");
        assert_eq!(got, expected, "payload mismatch for key {k}");
        if was_in_ram {
            in_ram += 1;
        } else {
            spilled_reloaded += 1;
        }
    }

    eprintln!(
        "Hybrid 2x spill verification: in_ram={in_ram} spilled_reloaded={spilled_reloaded} total={entry_count}"
    );
    assert!(in_ram > 0, "expected hot entries to remain in RAM");
    assert!(
        spilled_reloaded > 0,
        "expected evicted entries to reload from NVMe disk spill"
    );

    cache.close().await.expect("close hybrid cache");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hybrid_cache_sizes_from_memory_budget_pool() {
    let total = 16u64 * 1024 * 1024 * 1024;
    let budget = MemoryBudget::from_total_bytes(total, MemoryProfile::Balanced);
    let cfg = QuorixHybridCacheConfig::from_memory_budget("budget-test", &budget, None, 0);
    assert_eq!(cfg.memory_bytes as u64, budget.foyer_cache_bytes);
    assert!(!cfg.disk_dir.is_some());

    let cache: QuorixHybridCache<u64, Vec<u8>> = QuorixHybridCache::open(cfg)
        .await
        .expect("open budget-sized RAM cache");
    assert_eq!(cache.memory_budget_bytes() as u64, budget.foyer_cache_bytes);
    assert!(!cache.is_disk_spill_enabled());
    cache.close().await.expect("close cache");
}
