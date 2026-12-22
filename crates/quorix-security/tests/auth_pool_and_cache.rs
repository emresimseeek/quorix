//! Integration tests:
//! - BCrypt (`$2a$`, `$2y$`, `$2b$`), PBKDF2-HMAC-SHA256/512, Argon2id hashing & verification
//! - Unknown username constant-time dummy verification
//! - Flood isolation (bounded isolated `auth` pool + IP rate limiter protect Tokio runtime)
//! - Instant `security_epoch` invalidation on password/role change
//! - HMAC cache TTL expiry and bounded IP map eviction using `SimClock`

use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_common::SimClock;
use quorix_security::{
    AuthError, AuthPoolConfig, AuthThreadPool, BasicAuthenticator, HmacAuthCache,
    HmacAuthCacheConfig, IpAuthRateLimiter, IpRateLimitConfig, PasswordAlgorithm, UserStore,
    hash_password, verify_dummy_password, verify_password,
};

fn build_authenticator(
    clock: Arc<SimClock>,
    pool_cfg: AuthPoolConfig,
    rl_cfg: IpRateLimitConfig,
    cache_cfg: HmacAuthCacheConfig,
) -> (
    Arc<UserStore>,
    Arc<IpAuthRateLimiter>,
    Arc<HmacAuthCache>,
    Arc<BasicAuthenticator>,
) {
    let users = Arc::new(UserStore::new());
    let rate_limiter = Arc::new(IpAuthRateLimiter::new(clock.clone(), rl_cfg));
    let cache = Arc::new(HmacAuthCache::new(clock, cache_cfg));
    let pool = Arc::new(AuthThreadPool::new(pool_cfg));
    let auth = Arc::new(BasicAuthenticator::new(
        users.clone(),
        rate_limiter.clone(),
        cache.clone(),
        pool,
    ));
    (users, rate_limiter, cache, auth)
}

#[test]
fn all_hash_formats_and_opensearch_2y_compatibility() {
    let pw = "S3cur3!Quorix#Pass";

    // BCrypt ($2b$, plus $2y$ and $2a$ OpenSearch/Java compatibility)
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

    // PBKDF2-HMAC-SHA256
    let pbkdf2_256 = hash_password(pw, PasswordAlgorithm::Pbkdf2Sha256).expect("pbkdf2-sha256");
    assert!(pbkdf2_256.starts_with("$pbkdf2-sha256$i="));
    assert!(verify_password(pw, &pbkdf2_256).expect("verify pbkdf2-sha256"));
    assert!(!verify_password("wrong-password", &pbkdf2_256).expect("wrong pbkdf2-sha256"));

    // PBKDF2-HMAC-SHA512
    let pbkdf2_512 = hash_password(pw, PasswordAlgorithm::Pbkdf2Sha512).expect("pbkdf2-sha512");
    assert!(pbkdf2_512.starts_with("$pbkdf2-sha512$i="));
    assert!(verify_password(pw, &pbkdf2_512).expect("verify pbkdf2-sha512"));
    assert!(!verify_password("wrong-password", &pbkdf2_512).expect("wrong pbkdf2-sha512"));

    // Argon2id
    let argon2 = hash_password(pw, PasswordAlgorithm::Argon2id).expect("argon2id");
    assert!(argon2.starts_with("$argon2id$v=19$m="));
    assert!(verify_password(pw, &argon2).expect("verify argon2id"));
    assert!(!verify_password("wrong-password", &argon2).expect("wrong argon2id"));

    // Invalid format rejected cleanly
    assert!(verify_password(pw, "$unknown$abc$def").is_err());

    // Dummy check always returns false
    assert!(!verify_dummy_password("any-password"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn flood_isolation_protects_tokio_runtime_and_cached_users() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let (users, _rl, _cache, auth) = build_authenticator(
        clock,
        AuthPoolConfig {
            num_threads: 2,
            max_queue_depth: 8,
        },
        IpRateLimitConfig {
            max_attempts_per_window: 3,
            window_ms: 60_000,
            lockout_ms: 60_000,
            max_tracked_ips: 1024,
        },
        HmacAuthCacheConfig {
            ttl_ms: 60_000,
            max_entries: 100,
        },
    );

    let admin_hash = hash_password("admin-secret", PasswordAlgorithm::Pbkdf2Sha256).expect("hash");
    users.upsert_user("admin", admin_hash, vec!["all_access".to_owned()]);

    let admin_ip = IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1));
    // Warm the HMAC cache for the legitimate user.
    let initial = auth
        .authenticate(admin_ip, "admin", "admin-secret")
        .await
        .expect("initial admin auth");
    assert_eq!(initial.username, "admin");

    // Launch a concurrent flood of invalid auth requests (both real and unknown usernames).
    let mut attacker_handles = Vec::new();
    for i in 0..80_u8 {
        let auth_ref = auth.clone();
        // Reuse a small set of attacker IPs so rate limiter engages, while overflowing queue.
        let ip = IpAddr::V4(Ipv4Addr::new(192, 0, 2, (i % 10) + 1));
        let user = if i % 2 == 0 {
            "admin".to_owned()
        } else {
            format!("ghost-{i}")
        };
        attacker_handles.push(tokio::spawn(async move {
            let res = auth_ref.authenticate(ip, &user, "bad-password").await;
            assert!(res.is_err());
        }));
    }

    // Simultaneously measure Tokio async timer responsiveness and valid cache-hit auths.
    let legit_auth = auth.clone();
    let legit_handle = tokio::spawn(async move {
        let mut max_timer_delay = Duration::ZERO;
        for _ in 0..50 {
            let res = legit_auth
                .authenticate(admin_ip, "admin", "admin-secret")
                .await;
            assert!(res.is_ok(), "cached authenticated request must never fail");

            let t0 = Instant::now();
            tokio::time::sleep(Duration::from_millis(1)).await;
            let delay = t0.elapsed();
            if delay > max_timer_delay {
                max_timer_delay = delay;
            }
        }
        max_timer_delay
    });

    let max_timer_delay = legit_handle.await.expect("legit task");
    for h in attacker_handles {
        h.await.expect("attacker task");
    }

    let stats = auth.stats();
    assert!(
        stats.rate_limited_rejections + stats.pool_rejections > 0,
        "expected attackers to be shed by rate limiter or pool saturation, got {stats:?}"
    );
    assert!(
        stats.cache_hits >= 50,
        "expected >= 50 cache hits, got {stats:?}"
    );
    assert!(
        max_timer_delay < Duration::from_millis(250),
        "Tokio async timer latency degraded excessively under auth flood: {max_timer_delay:?}"
    );
}

#[tokio::test]
async fn instant_security_epoch_invalidation_on_password_and_role_change() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let (users, _rl, _cache, auth) = build_authenticator(
        clock,
        AuthPoolConfig {
            num_threads: 2,
            max_queue_depth: 16,
        },
        IpRateLimitConfig::default(),
        HmacAuthCacheConfig {
            ttl_ms: 60_000,
            max_entries: 100,
        },
    );

    let old_hash = hash_password("old-pass-1", PasswordAlgorithm::Pbkdf2Sha256).expect("old hash");
    let epoch1 = users.upsert_user("alice", old_hash, vec!["reader".to_owned()]);
    let ip = IpAddr::V4(Ipv4Addr::new(10, 1, 2, 3));

    // 1st auth -> cache miss, pool verification.
    let u1 = auth
        .authenticate(ip, "alice", "old-pass-1")
        .await
        .expect("1st auth");
    assert_eq!(u1.security_epoch, epoch1);
    assert_eq!(u1.roles, vec!["reader".to_owned()]);

    // 2nd auth -> cache hit, NO extra pool verification.
    let u2 = auth
        .authenticate(ip, "alice", "old-pass-1")
        .await
        .expect("2nd auth");
    assert_eq!(u2.security_epoch, epoch1);

    let mid_stats = auth.stats();
    assert_eq!(mid_stats.cache_hits, 1);
    assert_eq!(mid_stats.pool_verifications, 1);

    // Password change atomically increments security_epoch.
    let new_hash = hash_password("new-pass-2", PasswordAlgorithm::Pbkdf2Sha256).expect("new hash");
    let epoch2 = users.set_password("alice", new_hash).expect("set password");
    assert!(epoch2 > epoch1);

    // Old password MUST be immediately rejected (never served from cache).
    let old_err = auth
        .authenticate(ip, "alice", "old-pass-1")
        .await
        .unwrap_err();
    assert_eq!(old_err, AuthError::InvalidCredentials);

    // New password succeeds on the new epoch.
    let u3 = auth
        .authenticate(ip, "alice", "new-pass-2")
        .await
        .expect("new pass auth");
    assert_eq!(u3.security_epoch, epoch2);

    // Role update also bumps security_epoch and invalidates old cached roles.
    let epoch3 = users
        .update_roles("alice", vec!["admin".to_owned()])
        .expect("update roles");
    assert!(epoch3 > epoch2);
    let u4 = auth
        .authenticate(ip, "alice", "new-pass-2")
        .await
        .expect("post-role auth");
    assert_eq!(u4.security_epoch, epoch3);
    assert_eq!(u4.roles, vec!["admin".to_owned()]);
}

#[tokio::test]
async fn ttl_expiry_and_bounded_ip_map_eviction_with_sim_clock() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let (users, rl, _cache, auth) = build_authenticator(
        clock.clone(),
        AuthPoolConfig {
            num_threads: 2,
            max_queue_depth: 16,
        },
        IpRateLimitConfig {
            max_attempts_per_window: 2,
            window_ms: 10_000,
            lockout_ms: 30_000,
            max_tracked_ips: 32,
        },
        HmacAuthCacheConfig {
            ttl_ms: 5_000,
            max_entries: 16,
        },
    );

    let hash = hash_password("secret", PasswordAlgorithm::Pbkdf2Sha256).expect("hash");
    users.upsert_user("bob", hash, vec!["user".to_owned()]);
    let ip = IpAddr::V4(Ipv4Addr::new(10, 9, 8, 7));

    // Populate cache, then verify hit before TTL expires.
    auth.authenticate(ip, "bob", "secret")
        .await
        .expect("miss auth");
    clock.advance_ms(4_999);
    auth.authenticate(ip, "bob", "secret")
        .await
        .expect("hit auth");
    assert_eq!(auth.stats().cache_hits, 1);
    assert_eq!(auth.stats().pool_verifications, 1);

    // Advance past TTL -> cache entry expires and triggers a new pool verification.
    clock.advance_ms(2);
    auth.authenticate(ip, "bob", "secret")
        .await
        .expect("post-ttl auth");
    assert_eq!(auth.stats().cache_hits, 1);
    assert_eq!(auth.stats().pool_verifications, 2);

    // Spoofed IP flood stays strictly bounded at max_tracked_ips.
    for i in 0..200_u16 {
        let spoofed = IpAddr::V4(Ipv4Addr::new(198, 51, (i / 256) as u8, (i % 256) as u8));
        rl.record_failure(spoofed);
        assert!(rl.tracked_ip_count() <= 32);
    }
    assert_eq!(rl.tracked_ip_count(), 32);

    // Verify lockout expires after lockout_ms on SimClock.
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
