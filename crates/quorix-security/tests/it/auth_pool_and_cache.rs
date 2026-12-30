//! Integration tests:
//! - BCrypt (`$2a$`, `$2y$`, `$2b$`), PBKDF2-HMAC-SHA256/512, Argon2id hashing & verification
//! - Unknown username constant-time dummy verification
//! - HMAC cache TTL expiry, generation invalidation, and stale-front pruning using `SimClock`
//! - Bounded IP rate-limiter eviction and lockout expiry

use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;

use quorix_common::SimClock;
use quorix_security::{
    AuthError, HmacAuthCache, HmacAuthCacheConfig, IpAuthRateLimiter, IpRateLimitConfig,
    PasswordAlgorithm, hash_password, verify_dummy_password, verify_password,
};

#[test]
fn all_hash_formats_and_opensearch_2y_compatibility() {
    let pw = "S3cur3!Quorix#Pass";

    let bcrypt_2b = hash_password(pw, PasswordAlgorithm::Bcrypt).expect("bcrypt hash");
    assert!(bcrypt_2b.starts_with("$2b$") || bcrypt_2b.starts_with("$2a$"));
    assert!(verify_password(pw, &bcrypt_2b).expect("verify bcrypt"));
    assert!(!verify_password("wrong-password", &bcrypt_2b).expect("wrong bcrypt"));

    let tail = &bcrypt_2b[4..];
    let bcrypt_2y = format!("$2y${tail}");
    let bcrypt_2a = format!("$2a${tail}");
    assert!(verify_password(pw, &bcrypt_2y).expect("verify $2y$"));
    assert!(!verify_password("wrong-password", &bcrypt_2y).expect("wrong $2y$"));
    assert!(verify_password(pw, &bcrypt_2a).expect("verify $2a$"));
    assert!(!verify_password("wrong-password", &bcrypt_2a).expect("wrong $2a$"));

    let pbkdf2_256 = hash_password(pw, PasswordAlgorithm::Pbkdf2Sha256).expect("pbkdf2-sha256");
    assert!(pbkdf2_256.starts_with("$pbkdf2-sha256$i="));
    assert!(verify_password(pw, &pbkdf2_256).expect("verify pbkdf2-sha256"));
    assert!(!verify_password("wrong-password", &pbkdf2_256).expect("wrong pbkdf2-sha256"));

    let pbkdf2_512 = hash_password(pw, PasswordAlgorithm::Pbkdf2Sha512).expect("pbkdf2-sha512");
    assert!(pbkdf2_512.starts_with("$pbkdf2-sha512$i="));
    assert!(verify_password(pw, &pbkdf2_512).expect("verify pbkdf2-sha512"));
    assert!(!verify_password("wrong-password", &pbkdf2_512).expect("wrong pbkdf2-sha512"));

    let argon2 = hash_password(pw, PasswordAlgorithm::Argon2id).expect("argon2id");
    assert!(argon2.starts_with("$argon2id$v=19$m="));
    assert!(verify_password(pw, &argon2).expect("verify argon2id"));
    assert!(!verify_password("wrong-password", &argon2).expect("wrong argon2id"));

    assert!(verify_password(pw, "$unknown$abc$def").is_err());
    assert!(!verify_dummy_password("any-password"));
}

#[test]
fn hmac_cache_ttl_expiry_and_stale_front_pruning() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let cache = HmacAuthCache::new(
        clock.clone(),
        HmacAuthCacheConfig {
            ttl_ms: 5_000,
            max_entries: 2,
        },
    );
    let digest = [7u8; 32];

    cache.insert_for_gen(1, 1, "u1", "p1", &digest, Vec::new());
    cache.insert_for_gen(1, 1, "u2", "p2", &digest, Vec::new());
    assert_eq!(cache.len(), 2);

    // Expire u1 and u2, then insert fresh u3 and u4; expired front entries must be pruned
    // without incrementing evictions.
    clock.advance_ms(5_001);
    cache.insert_for_gen(1, 1, "u3", "p3", &digest, Vec::new());
    cache.insert_for_gen(1, 1, "u4", "p4", &digest, Vec::new());
    assert_eq!(cache.cache_stats().evictions, 0);
    assert_eq!(cache.len(), 2);
    assert!(cache.get_for_gen(1, 1, "u3", "p3", &digest).is_some());
    assert!(cache.get_for_gen(1, 1, "u4", "p4", &digest).is_some());

    // Inserting u5 while u3 and u4 are live evicts oldest live entry (u3).
    cache.insert_for_gen(1, 1, "u5", "p5", &digest, Vec::new());
    assert_eq!(cache.cache_stats().evictions, 1);
    assert!(cache.get_for_gen(1, 1, "u3", "p3", &digest).is_none());
    assert!(cache.get_for_gen(1, 1, "u4", "p4", &digest).is_some());
    assert!(cache.get_for_gen(1, 1, "u5", "p5", &digest).is_some());

    // A mismatched generation misses immediately.
    assert!(cache.get_for_gen(1, 2, "u4", "p4", &digest).is_none());

    // Changing TTL clears existing entries.
    cache.set_ttl_ms(10_000);
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.queue_len(), 0);

    // Wall-clock NTP jumps do not affect monotonic expiry.
    let cache = HmacAuthCache::new(
        clock.clone(),
        HmacAuthCacheConfig {
            ttl_ms: 5_000,
            max_entries: 2,
        },
    );
    cache.insert_for_gen(1, 1, "ntp", "pw", &digest, Vec::new());
    clock.set_unix_ms(0);
    clock.advance_ms(5_001);
    assert!(cache.get_for_gen(1, 1, "ntp", "pw", &digest).is_none());

    // Expiring, looking up, and re-inserting the same key many times keeps the queue bounded.
    for _ in 0..50 {
        cache.insert_for_gen(1, 1, "loop", "pw", &digest, Vec::new());
        clock.advance_ms(5_001);
        assert!(cache.get_for_gen(1, 1, "loop", "pw", &digest).is_none());
        assert!(
            cache.queue_len() <= 4,
            "queue grew to {}",
            cache.queue_len()
        );
    }
    // Re-inserting behind a live front entry also compacts the queue at 2 * max_entries.
    cache.insert_for_gen(1, 1, "front", "pw", &digest, Vec::new());
    for _ in 0..50 {
        cache.insert_for_gen(1, 1, "churn", "pw", &digest, Vec::new());
        assert!(
            cache.queue_len() <= 4,
            "queue grew to {}",
            cache.queue_len()
        );
    }
    assert_eq!(cache.cache_stats().evictions, 0);
}

#[test]
fn bounded_ip_rate_limiter_eviction_and_lockout_expiry() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let rl = IpAuthRateLimiter::new(
        clock.clone(),
        IpRateLimitConfig {
            max_attempts_per_window: 2,
            window_ms: 10_000,
            lockout_ms: 30_000,
            max_tracked_ips: 32,
        },
    );

    for i in 0..200_u16 {
        let spoofed = IpAddr::V4(Ipv4Addr::new(198, 51, (i / 256) as u8, (i % 256) as u8));
        rl.record_failure(spoofed);
        assert!(rl.tracked_ip_count() <= 32);
    }
    assert_eq!(rl.tracked_ip_count(), 32);

    let locked_ip = IpAddr::V4(Ipv4Addr::new(203, 0, 113, 42));
    rl.record_failure(locked_ip);
    rl.record_failure(locked_ip);
    assert!(matches!(
        rl.check(locked_ip),
        Err(AuthError::RateLimited {
            retry_after_ms: 30_000
        })
    ));
    clock.advance_ms(30_000);
    assert!(rl.check(locked_ip).is_ok());
}
