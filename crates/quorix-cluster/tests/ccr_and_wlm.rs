//! Integration tests: CCR lifecycle (all 11 operations) + CCS remote registry,
//! and WLM quota isolation / RAII admission guard behavior.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_cluster::{
    CcrReplicationManager, FollowerState, QueryGroup, RemoteClusterConfig, RemoteClusterRegistry,
    ResiliencyMode, ResourceLimits, WlmManager, WlmRejection, parse_ccs_target, resolve_ccs_target,
};

#[test]
fn ccs_target_parser_and_remote_cluster_registry() {
    assert_eq!(
        parse_ccs_target("remote_cluster:logs-*"),
        (Some("remote_cluster"), "logs-*")
    );
    assert_eq!(parse_ccs_target("logs-*"), (None, "logs-*"));
    assert_eq!(parse_ccs_target(":logs-*"), (None, ":logs-*"));
    assert_eq!(
        parse_ccs_target("remote:index:with:colon"),
        (Some("remote"), "index:with:colon")
    );

    let registry = RemoteClusterRegistry::new();
    assert!(registry.is_empty());
    let config = RemoteClusterConfig::new("remote_a", vec!["127.0.0.1:9301".to_owned()])
        .with_mode("proxy")
        .with_skip_unavailable(true);
    registry.register(config.clone()).expect("register remote");
    assert!(registry.contains("remote_a"));
    assert_eq!(registry.len(), 1);
    assert_eq!(registry.get("remote_a"), Some(config.clone()));
    assert_eq!(registry.list(), vec![config]);

    let (pattern, resolved) = resolve_ccs_target(&registry, "remote_a:logs-*").expect("resolve");
    assert_eq!(pattern, "logs-*");
    assert_eq!(
        resolved.as_ref().map(|c| c.alias.as_str()),
        Some("remote_a")
    );

    let (pattern, resolved) = resolve_ccs_target(&registry, "local-index").expect("local");
    assert_eq!(pattern, "local-index");
    assert!(resolved.is_none());

    let err = resolve_ccs_target(&registry, "missing:logs-*").expect_err("unknown remote");
    assert_eq!(err.status_code(), 400);

    let removed = registry.remove("remote_a").expect("removed");
    assert_eq!(removed.alias, "remote_a");
    assert!(registry.is_empty());
}

#[test]
fn ccr_autofollow_and_follower_lifecycle_all_11_ops() {
    let manager = CcrReplicationManager::new();

    // Create/update autofollow pattern.
    let rule = manager
        .create_autofollow_pattern("leader-cluster", "logs-*", Some("logs-rule"))
        .expect("create autofollow");
    assert_eq!(rule.key(), "logs-rule");
    assert_eq!(manager.autofollow_rules().len(), 1);
    // Re-creating updates in place.
    manager
        .create_autofollow_pattern("leader-cluster", "logs-*", Some("logs-rule"))
        .expect("update autofollow");
    assert_eq!(manager.autofollow_rules().len(), 1);

    let stats = manager.autofollow_stats();
    assert_eq!(stats.len(), 1);
    assert_eq!(stats[0].autofollow_name, "logs-rule");
    assert_eq!(stats[0].num_success_start_replication, 0);

    // Start follower.
    let follower = manager
        .start_follower("logs-2026", "leader-cluster", "logs-2026")
        .expect("start follower");
    assert_eq!(follower.state, FollowerState::Syncing);
    assert_eq!(follower.index, "logs-2026");

    let dup = manager.start_follower("logs-2026", "leader-cluster", "logs-2026");
    assert!(dup.is_err());

    let stats = manager.autofollow_stats();
    assert_eq!(stats[0].num_success_start_replication, 1);

    // Status.
    let status = manager.status("logs-2026").expect("status");
    assert_eq!(status.state.as_str(), "SYNCING");
    assert_eq!(status.leader_alias, "leader-cluster");
    assert_eq!(status.leader_index, "logs-2026");

    // Pause.
    let paused = manager.pause_follower("logs-2026").expect("pause");
    assert_eq!(paused.state, FollowerState::Paused);
    assert_eq!(
        manager.status("logs-2026").expect("status").state.as_str(),
        "PAUSED"
    );
    assert_eq!(
        manager
            .status("logs-2026")
            .expect("status")
            .num_paused_times,
        1
    );

    // Resume.
    let resumed = manager.resume_follower("logs-2026").expect("resume");
    assert_eq!(resumed.state, FollowerState::Syncing);
    assert_eq!(
        manager.status("logs-2026").expect("status").state.as_str(),
        "SYNCING"
    );

    // Update settings.
    let mut settings = BTreeMap::new();
    settings.insert("max_read_batch_size".to_owned(), "1024".to_owned());
    settings.insert("sync_interval".to_owned(), "500ms".to_owned());
    let updated = manager
        .update_follower("logs-2026", settings)
        .expect("update follower");
    assert_eq!(
        updated
            .settings
            .get("max_read_batch_size")
            .map(String::as_str),
        Some("1024")
    );
    assert_eq!(
        updated.settings.get("sync_interval").map(String::as_str),
        Some("500ms")
    );

    // Stop.
    let stopped = manager.stop_follower("logs-2026").expect("stop");
    assert_eq!(stopped.state, FollowerState::Stopped);
    assert_eq!(
        manager.status("logs-2026").expect("status").state.as_str(),
        "STOPPED"
    );
    assert!(manager.resume_follower("logs-2026").is_err());

    // Follower stats and leader stats.
    let follower_stats = manager.follower_stats();
    assert_eq!(follower_stats.len(), 1);
    assert_eq!(follower_stats[0].follower_index, "logs-2026");
    assert_eq!(follower_stats[0].status, "STOPPED");
    assert_eq!(follower_stats[0].num_paused_times, 1);
    assert!(!follower_stats[0].follower_index_uuid.is_empty());

    let leader_stats = manager.leader_stats();
    assert_eq!(leader_stats.len(), 1);
    assert_eq!(leader_stats[0].leader_index, "logs-2026");
    assert_eq!(leader_stats[0].num_replicated_indices, 1);

    // Delete autofollow pattern (by leader_alias + pattern, as HTTP DELETE does).
    let deleted = manager
        .delete_autofollow_pattern("leader-cluster", "logs-*")
        .expect("delete autofollow");
    assert_eq!(deleted.key(), "logs-rule");
    assert!(manager.autofollow_rules().is_empty());
    assert!(manager.autofollow_stats().is_empty());

    // Unknown follower status errors.
    assert!(manager.status("missing-index").is_err());
    assert!(manager.pause_follower("missing-index").is_err());
}

#[test]
fn wlm_enforced_quota_isolates_groups_and_raii_releases_usage() {
    let manager = WlmManager::new();
    manager
        .create_query_group(QueryGroup::new(
            "group-a",
            ResiliencyMode::Enforced,
            ResourceLimits::new(Some(0.5), Some(0.5)),
        ))
        .expect("create group A");
    manager
        .create_query_group(QueryGroup::new(
            "group-b",
            ResiliencyMode::Enforced,
            ResourceLimits::new(Some(0.5), Some(0.5)),
        ))
        .expect("create group B");

    assert_eq!(manager.list_query_groups().len(), 2);
    assert_eq!(
        manager.get_query_group("group-a").expect("get A").name,
        "group-a"
    );

    // Saturate Group A's enforced CPU quota (0.3 + 0.2 = 0.5).
    let guard_a1 = manager.admit_query("group-a", 0.3, 0.1).expect("admit A1");
    let guard_a2 = manager.admit_query("group-a", 0.2, 0.1).expect("admit A2");
    let rejected = manager.admit_query("group-a", 0.1, 0.1);
    assert!(matches!(rejected, Err(WlmRejection::QuotaExceeded)));
    // Memory quota also enforced independently.
    let rejected_mem = manager.admit_query("group-a", 0.0, 0.5);
    assert!(matches!(rejected_mem, Err(WlmRejection::QuotaExceeded)));

    let stats_a = manager.query_group_stats("group-a").expect("stats A");
    assert_eq!(stats_a.total_rejections, 2);
    assert_eq!(stats_a.total_completions, 0);
    assert!((stats_a.current_usage.cpu - 0.5).abs() < 1e-9);
    assert!((stats_a.current_usage.memory - 0.2).abs() < 1e-9);

    // While Group A is saturated, Group B admits and completes 100% of 100 requests with no
    // starvation, zero rejections, and zero residual usage.
    for _ in 0..100 {
        let guard_b = manager
            .admit_query("group-b", 0.1, 0.1)
            .expect("group B must not be starved");
        drop(guard_b);
    }
    let stats_b = manager.query_group_stats("group-b").expect("stats B");
    assert_eq!(stats_b.total_completions, 100);
    assert_eq!(stats_b.total_rejections, 0);
    assert_eq!(stats_b.total_cancellations, 0);
    assert!(stats_b.current_usage.cpu.abs() < 1e-12);
    assert!(stats_b.current_usage.memory.abs() < 1e-12);

    // Cancellation is tracked separately and frees quota.
    let guard_cancel = manager
        .admit_query("group-b", 0.5, 0.5)
        .expect("admit B cancel");
    guard_cancel.cancel();
    let stats_b = manager.query_group_stats("group-b").expect("stats B");
    assert_eq!(stats_b.total_cancellations, 1);
    assert_eq!(stats_b.total_completions, 100);
    assert!(stats_b.current_usage.cpu.abs() < 1e-12);

    // Dropping Group A's RAII guards frees quota immediately.
    drop(guard_a1);
    drop(guard_a2);
    let stats_a = manager.query_group_stats("group-a").expect("stats A");
    assert!(stats_a.current_usage.cpu.abs() < 1e-12);
    assert!(stats_a.current_usage.memory.abs() < 1e-12);
    assert_eq!(stats_a.total_completions, 2);

    let guard_a3 = manager
        .admit_query("group-a", 0.5, 0.5)
        .expect("admission resumes after release");
    assert_eq!(guard_a3.group_name(), "group-a");
    drop(guard_a3);
}

#[test]
fn wlm_soft_and_monitor_modes_crud_and_stats() {
    let manager = WlmManager::new();
    manager
        .create_query_group_from_spec(
            "soft-group",
            ResiliencyMode::Soft,
            ResourceLimits::new(Some(0.1), Some(0.1)),
        )
        .expect("create soft");
    let guard = manager
        .admit_query("soft-group", 0.9, 0.9)
        .expect("soft mode admits over limit");
    drop(guard);
    let stats = manager.query_group_stats("soft-group").expect("stats");
    assert_eq!(stats.total_completions, 1);
    assert_eq!(stats.total_rejections, 0);

    let updated = manager
        .update_query_group(
            "soft-group",
            Some(ResiliencyMode::Monitor),
            Some(ResourceLimits::new(Some(0.25), None)),
        )
        .expect("update");
    assert_eq!(updated.resiliency_mode, ResiliencyMode::Monitor);
    assert_eq!(updated.resource_limits.cpu, Some(0.25));

    let guard = manager
        .admit_query("soft-group", 1.0, 1.0)
        .expect("monitor mode admits");
    drop(guard);

    let node_stats = manager.node_stats("node-1");
    assert_eq!(node_stats.node_id, "node-1");
    assert_eq!(node_stats.query_groups.len(), 1);
    assert_eq!(node_stats.query_groups[0].name, "soft-group");
    assert_eq!(node_stats.query_groups[0].total_completions, 2);

    // Unknown group and audit query CRUD errors.
    assert_eq!(
        manager.admit_query("missing", 0.1, 0.1).unwrap_err(),
        WlmRejection::QueryGroupNotFound
    );
    assert_eq!(
        manager
            .admit_query("missing", 0.1, 0.1)
            .unwrap_err()
            .status_code(),
        404
    );
    assert!(manager.get_query_group("missing").is_err());
    assert!(manager.delete_query_group("missing").is_err());

    let deleted = manager.delete_query_group("soft-group").expect("delete");
    assert_eq!(deleted.name, "soft-group");
    assert!(manager.list_query_groups().is_empty());
    assert!(manager.stats().is_empty());
}
