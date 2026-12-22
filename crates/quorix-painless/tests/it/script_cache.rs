//! S3-FIFO compiled script cache, XXH3 key isolation, TTL expiry, Tier-1
//! eviction, and sliding-window compilation rate limiter tests.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::sync::Arc;
use std::time::Duration;

use quorix_painless::{
    CompilationRateLimit, ManualScriptCacheClock, ScriptCache, ScriptCacheConfig, ScriptCacheError,
    ScriptCacheKey, ScriptCompilationRateSetting, ScriptContext, Tier0Vm,
};

fn fast_config(max_size: usize) -> ScriptCacheConfig {
    ScriptCacheConfig::new()
        .with_max_size(max_size)
        .with_rate_limit(CompilationRateLimit::new(10_000, Duration::from_secs(300)))
}

#[test]
fn cache_hits_misses_and_key_isolation() {
    let cache = ScriptCache::with_config(fast_config(100));

    let first = cache
        .get_or_compile("return 1;", ScriptContext::PainlessTest, "{}")
        .expect("compile first");
    assert!(!first.hit);
    assert_eq!(first.script.source(), "return 1;");
    assert_eq!(first.script.context(), ScriptContext::PainlessTest);
    assert_eq!(first.script.param_schema(), "{}");

    let hit = cache
        .get_or_compile("return 1;", ScriptContext::PainlessTest, "{}")
        .expect("cache hit");
    assert!(hit.hit);
    assert!(Arc::ptr_eq(&first.script, &hit.script));

    // Different context with identical source is a distinct key.
    let other_context = cache
        .get_or_compile("return 1;", ScriptContext::Score, "{}")
        .expect("compile score context");
    assert!(!other_context.hit);
    assert_ne!(first.script.key(), other_context.script.key());

    // Different parameter schema with identical source+context is a distinct key.
    let other_schema = cache
        .get_or_compile("return 1;", ScriptContext::PainlessTest, "{\"x\":\"int\"}")
        .expect("compile schema variant");
    assert!(!other_schema.hit);
    assert_ne!(first.script.key(), other_schema.script.key());
    assert_ne!(other_context.script.key(), other_schema.script.key());

    // Switching param schema loses the frequency counter in that queue slot.
    let stats = cache.stats();
    assert_eq!(stats.compilations, 3);
    assert_eq!(stats.misses, 3);
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.compilation_limit_triggered, 0);
    assert_eq!(stats.entries, 3);

    // Execute through the cached handle to verify the stored Tier-0 bytecode.
    let mut arena = quorix_painless::ScriptArena::with_default_limits();
    let output = first
        .script
        .execute_tier0(&mut arena, &quorix_painless::Tier0Inputs::default())
        .expect("execute cached bytecode");
    assert_eq!(
        output
            .value
            .as_i64()
            .or_else(|| output.value.as_i32().map(i64::from)),
        Some(1)
    );
}

#[test]
fn script_cache_key_is_deterministic_and_isolated() {
    let base = ScriptCacheKey::new("return 2 + 2;", ScriptContext::Score, "a:int,b:int");
    let same = ScriptCacheKey::new("return 2 + 2;", ScriptContext::Score, "a:int,b:int");
    let diff_source = ScriptCacheKey::new("return 2 + 3;", ScriptContext::Score, "a:int,b:int");
    let diff_context = ScriptCacheKey::new("return 2 + 2;", ScriptContext::Filter, "a:int,b:int");
    let diff_schema = ScriptCacheKey::new("return 2 + 2;", ScriptContext::Score, "a:long");

    assert_eq!(base, same);
    assert_eq!(base.as_u64(), same.as_u64());
    assert_ne!(base, diff_source);
    assert_ne!(base, diff_context);
    assert_ne!(base, diff_schema);
    assert_ne!(base.as_u64(), 0);
}

#[test]
fn s3_fifo_evicts_cold_entries_and_gives_hot_entries_second_chance() {
    let cache = ScriptCache::with_config(fast_config(2));

    let a = cache
        .get_or_compile("return 1;", ScriptContext::PainlessTest, "")
        .expect("a");
    let b = cache
        .get_or_compile("return 2;", ScriptContext::PainlessTest, "")
        .expect("b");
    assert!(!a.hit && !b.hit);
    assert_eq!(cache.stats().entries, 2);

    // Touch A so it gets a positive S3-FIFO frequency counter.
    let a_hit = cache
        .get_or_compile("return 1;", ScriptContext::PainlessTest, "")
        .expect("hit a");
    assert!(a_hit.hit);

    // Inserting C over capacity evicts cold B, not the recently used A.
    let c = cache
        .get_or_compile("return 3;", ScriptContext::PainlessTest, "")
        .expect("c");
    assert!(!c.hit);
    assert_eq!(cache.stats().entries, 2);
    assert_eq!(cache.stats().cache_evictions, 1);

    let still_hot = cache
        .get_or_compile("return 1;", ScriptContext::PainlessTest, "")
        .expect("a still cached");
    assert!(still_hot.hit);

    let c_still_cached = cache
        .get_or_compile("return 3;", ScriptContext::PainlessTest, "")
        .expect("c still cached");
    assert!(c_still_cached.hit);

    // B was evicted and must be recompiled.
    let b_again = cache
        .get_or_compile("return 2;", ScriptContext::PainlessTest, "")
        .expect("b recompiled");
    assert!(!b_again.hit);
    assert_eq!(cache.stats().entries, 2);
    assert_eq!(cache.stats().compilations, 4);
}

#[test]
fn cache_eviction_removes_dead_tier1_slab_script() {
    let cache = ScriptCache::with_config(fast_config(2));
    let a = cache
        .get_or_compile("return 1 + 1;", ScriptContext::PainlessTest, "")
        .expect("compile a");
    let tier1 = a
        .script
        .promote_to_tier1(cache.slab_engine())
        .expect("promote to Tier-1");
    let script_id = tier1.script_id();
    assert!(a.script.has_live_tier1());
    assert!(cache.slab_engine().manager().contains_script(script_id));

    // Executing through the cache handle uses the live Tier-1 script.
    let mut arena = quorix_painless::ScriptArena::with_default_limits();
    let output = a
        .script
        .execute(
            cache.slab_engine(),
            &mut arena,
            &quorix_painless::Tier0Inputs::default(),
        )
        .expect("execute promoted script");
    assert_eq!(
        output
            .value
            .as_i64()
            .or_else(|| output.value.as_i32().map(i64::from)),
        Some(2)
    );

    let b = cache
        .get_or_compile("return 2 + 2;", ScriptContext::PainlessTest, "")
        .expect("compile b");
    assert_eq!(b.script.source(), "return 2 + 2;");
    let c = cache
        .get_or_compile("return 3 + 3;", ScriptContext::PainlessTest, "")
        .expect("compile c");
    assert_eq!(c.script.source(), "return 3 + 3;");

    assert!(
        tier1.is_evicted(),
        "Tier-1 handle must be cleared on eviction"
    );
    assert!(
        !cache.slab_engine().manager().contains_script(script_id),
        "CodeSlabManager must drop evicted Tier-1 script"
    );
    assert!(!a.script.has_live_tier1());
}

#[test]
fn ttl_expiry_forces_recompilation() {
    let clock = Arc::new(ManualScriptCacheClock::new(1_000));
    let config = fast_config(10).with_expire(Some(Duration::from_secs(60)));
    let cache = ScriptCache::with_config_and_clock(config, clock.clone());

    let first = cache
        .get_or_compile("return 7;", ScriptContext::PainlessTest, "")
        .expect("first compile");
    assert!(!first.hit);

    clock.advance(Duration::from_secs(60));
    let second = cache
        .get_or_compile("return 7;", ScriptContext::PainlessTest, "")
        .expect("recompile after expiry");
    assert!(!second.hit, "expired entry must be treated as a miss");
    let stats = cache.stats();
    assert_eq!(stats.compilations, 2);
    assert_eq!(stats.misses, 2);
    assert_eq!(stats.cache_evictions, 1);
    assert_eq!(stats.entries, 1);
}

#[test]
fn rate_limiter_allows_150_distinct_scripts_then_rejects_151st_and_resets() {
    let clock = Arc::new(ManualScriptCacheClock::new(0));
    let config = ScriptCacheConfig::new()
        .with_max_size(500)
        .with_rate_limit(CompilationRateLimit::new(150, Duration::from_secs(300)));
    let cache = ScriptCache::with_config_and_clock(config, clock.clone());

    for i in 0..150 {
        let source = format!("return {i} + 1;");
        let lookup = cache
            .get_or_compile(&source, ScriptContext::PainlessTest, "")
            .unwrap_or_else(|err| panic!("script {i} should compile: {err}"));
        assert!(!lookup.hit);
    }
    assert_eq!(cache.stats().compilations, 150);

    // 151st distinct uncached script within 5 minutes triggers the limiter.
    let err = cache
        .get_or_compile("return 151;", ScriptContext::PainlessTest, "")
        .expect_err("151st distinct script must be rate limited");
    assert!(matches!(
        err,
        ScriptCacheError::RateLimitExceeded {
            limit: 150,
            window,
            ..
        } if window == Duration::from_secs(300)
    ));
    assert_eq!(err.to_quorix_error().status_code(), 429);
    assert_eq!(
        err.to_quorix_error().error_type(),
        "circuit_breaking_exception"
    );
    let stats = cache.stats();
    assert_eq!(stats.compilation_limit_triggered, 1);
    assert_eq!(stats.compilations, 150);

    // Cache hits bypass the rate limiter completely.
    let hit = cache
        .get_or_compile("return 0 + 1;", ScriptContext::PainlessTest, "")
        .expect("cached script still executes while rate limited");
    assert!(hit.hit);
    let mut arena = quorix_painless::ScriptArena::with_default_limits();
    let output = Tier0Vm::new()
        .execute(
            hit.script.bytecode(),
            &mut arena,
            &quorix_painless::Tier0Inputs::default(),
        )
        .expect("execute cached script");
    assert_eq!(
        output
            .value
            .as_i64()
            .or_else(|| output.value.as_i32().map(i64::from)),
        Some(1)
    );

    // Advancing past 5m expires the sliding window and allows compilation again.
    clock.advance(Duration::from_secs(300) + Duration::from_millis(1));
    let fresh = cache
        .get_or_compile("return 999;", ScriptContext::PainlessTest, "")
        .expect("window reset allows new compilation");
    assert!(!fresh.hit);
    assert_eq!(cache.stats().compilations, 151);
}

#[test]
fn failed_compilation_does_not_consume_rate_limit_token() {
    let clock = Arc::new(ManualScriptCacheClock::new(0));
    let config = ScriptCacheConfig::new()
        .with_max_size(10)
        .with_rate_limit(CompilationRateLimit::new(1, Duration::from_secs(300)));
    let cache = ScriptCache::with_config_and_clock(config, clock);

    let err = cache
        .get_or_compile("return ;;; broken", ScriptContext::PainlessTest, "")
        .expect_err("invalid syntax must fail");
    assert!(matches!(err, ScriptCacheError::Compile(_)));

    // The failed compile rolled back its reservation, so one valid script still fits.
    let ok = cache
        .get_or_compile("return 42;", ScriptContext::PainlessTest, "")
        .expect("first valid compilation must succeed");
    assert!(!ok.hit);
    assert_eq!(cache.stats().compilations, 1);
    assert_eq!(cache.stats().compilation_limit_triggered, 0);
}

#[test]
fn parses_compilation_rate_setting_formats() {
    let default = ScriptCompilationRateSetting::parse("150/5m").expect("150/5m");
    assert_eq!(
        default,
        ScriptCompilationRateSetting::Rate(CompilationRateLimit::new(
            150,
            Duration::from_secs(300)
        ))
    );
    let per_second = ScriptCompilationRateSetting::parse("10/1s").expect("10/1s");
    assert_eq!(
        per_second,
        ScriptCompilationRateSetting::Rate(CompilationRateLimit::new(10, Duration::from_secs(1)))
    );
    let use_context = ScriptCompilationRateSetting::parse("use-context").expect("use-context");
    assert_eq!(use_context, ScriptCompilationRateSetting::UseContext);
    assert_eq!(
        use_context.resolved_limit(),
        CompilationRateLimit::new(150, Duration::from_secs(300))
    );
    assert!(ScriptCompilationRateSetting::parse("0/5m").is_err());
    assert!(ScriptCompilationRateSetting::parse("150").is_err());
    assert!(ScriptCompilationRateSetting::parse("150/0s").is_err());
}

#[test]
fn dynamic_max_size_shrink_evicts_entries() {
    let cache = ScriptCache::with_config(fast_config(5));
    for i in 0..5 {
        cache
            .get_or_compile(&format!("return {i};"), ScriptContext::PainlessTest, "")
            .expect("compile");
    }
    assert_eq!(cache.len(), 5);

    cache.set_max_size(2);
    assert_eq!(cache.config().max_size, 2);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.stats().cache_evictions, 3);
}
