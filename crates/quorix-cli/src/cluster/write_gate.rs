//! What a primary checks before it accepts a write: the lease and the active copies.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use openraft::type_config::async_runtime::Instant as _;
use quorix_common::{MetadataStore, QuorixError, QuorixResult};

use super::core::ClusterCore;

/// `wait_for_active_shards` of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveShards {
    /// At least this many copies (the primary included).
    Count(u64),
    /// Every copy of the index.
    All,
}

impl ActiveShards {
    /// Parses `all` or a count.
    pub fn parse(raw: &str) -> QuorixResult<Self> {
        if raw == "all" {
            return Ok(Self::All);
        }
        let count: i64 = raw.parse().map_err(|_| QuorixError::IllegalArgument {
            reason: format!("cannot parse ActiveShardCount[{raw}]"),
        })?;
        u64::try_from(count)
            .map(Self::Count)
            .map_err(|_| QuorixError::IllegalArgument {
                reason: "shard count cannot be a negative value".to_owned(),
            })
    }

    /// Copies that must be active when the index has `total` copies.
    #[must_use]
    pub fn needed(self, total: u64) -> u64 {
        match self {
            Self::Count(n) => n,
            Self::All => total,
        }
    }
}

/// `true` while the node's contact to the leader is young enough for it to accept writes.
///
/// `since_contact` is the time since the last contact; `None` means there was none.
#[must_use]
pub fn lease_holds(since_contact: Option<Duration>, lease: Duration) -> bool {
    since_contact.is_some_and(|age| age <= lease)
}

/// Time since `contact_ms` (Unix milliseconds), `None` when there was no contact (`0`).
#[must_use]
pub fn age_of_contact(contact_ms: u64, now_ms: u64) -> Option<Duration> {
    (contact_ms != 0).then(|| Duration::from_millis(now_ms.saturating_sub(contact_ms)))
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Refuses a write when this node has no recent contact to a leader that has a quorum. The
/// refusal comes before the write, so the sender may route the request again.
///
/// A leader needs an acknowledgement of a quorum within the lease (a leader that lost its
/// followers must not accept writes); a follower needs a message of the leader within it. A
/// group with one voter holds the lease alone.
pub fn check_lease(core: &ClusterCore, lease: Duration) -> QuorixResult<()> {
    let metrics = core.metrics();
    let held = if metrics.current_leader == Some(core.raft_id) {
        metrics.membership_config.membership().voter_ids().count() <= 1
            || lease_holds(
                metrics.last_quorum_acked.as_ref().map(|at| at.elapsed()),
                lease,
            )
    } else {
        lease_holds(
            age_of_contact(core.raft.last_leader_contact_ms(), now_unix_ms()),
            lease,
        )
    };
    if held {
        Ok(())
    } else {
        Err(QuorixError::ClusterManagerNotDiscovered {
            reason: format!(
                "raft lease expired: this node has had no contact to the cluster manager within {} ms",
                lease.as_millis()
            ),
        })
    }
}

/// Returns whether this node may answer a `preference=_only_local` read now.
///
/// A node that is already caught up but has lost its lease refuses immediately so a cut-off
/// node never waits or serves stale data. When the node is still finishing startup (new leader
/// blank entry or waiting for its first heartbeat) or applying committed log entries
/// (`last_applied < cluster_committed`), wait up to `min(deadline, now + lease)` for Raft
/// progress before refusing.
pub async fn wait_local_fresh(
    core: &ClusterCore,
    lease: Duration,
    deadline: tokio::time::Instant,
) -> bool {
    if core.is_caught_up() {
        return check_lease(core, lease).is_ok();
    }
    let stop = deadline.min(tokio::time::Instant::now() + lease);
    loop {
        let mut changes = core.raft.subscribe();
        if core.is_caught_up() {
            return check_lease(core, lease).is_ok();
        }
        let now = tokio::time::Instant::now();
        if now >= stop {
            return false;
        }
        let slice = (stop - now).min(Duration::from_millis(10));
        tokio::select! {
            _ = changes.changed() => {}
            () = tokio::time::sleep(slice) => {}
        }
    }
}

/// Waits via [`wait_local_fresh`] only for `preference=_only_local`; otherwise evaluates
/// freshness synchronously so other preferences never stall on local catch-up.
pub async fn local_fresh_for(
    core: &ClusterCore,
    preference: &quorix_http::SearchPreference,
    deadline: tokio::time::Instant,
) -> bool {
    let lease = Duration::from_millis(core.settings.raft_timing.election_timeout_max_ms);
    if matches!(preference, quorix_http::SearchPreference::OnlyLocal) {
        wait_local_fresh(core, lease, deadline).await
    } else {
        core.is_caught_up() && check_lease(core, lease).is_ok()
    }
}

/// `true` when `active` copies meet `wanted` for an index with `total` copies.
#[must_use]
pub fn active_enough(wanted: ActiveShards, active: u64, total: u64) -> bool {
    active >= wanted.needed(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_all_are_read_and_bad_values_refused() {
        assert_eq!(ActiveShards::parse("all").unwrap(), ActiveShards::All);
        assert_eq!(ActiveShards::parse("2").unwrap(), ActiveShards::Count(2));
        assert_eq!(ActiveShards::parse("0").unwrap(), ActiveShards::Count(0));
        assert!(ActiveShards::parse("-1").is_err());
        assert!(ActiveShards::parse("most").is_err());
    }

    #[test]
    fn all_needs_every_copy_and_a_count_needs_that_many() {
        assert!(active_enough(ActiveShards::Count(2), 2, 3));
        assert!(!active_enough(ActiveShards::Count(2), 1, 3));
        assert!(active_enough(ActiveShards::All, 3, 3));
        assert!(!active_enough(ActiveShards::All, 2, 3));
        assert!(active_enough(ActiveShards::Count(0), 1, 3));
    }

    #[test]
    fn the_lease_ends_exactly_after_its_length_and_never_holds_without_contact() {
        let lease = Duration::from_secs(3);
        assert!(lease_holds(Some(Duration::from_secs(3)), lease));
        assert!(!lease_holds(Some(Duration::from_millis(3001)), lease));
        assert!(!lease_holds(None, lease));
        assert_eq!(age_of_contact(0, 5_000), None);
        assert_eq!(
            age_of_contact(2_000, 5_000),
            Some(Duration::from_millis(3000))
        );
        // A clock that went back is not an old contact.
        assert_eq!(age_of_contact(9_000, 5_000), Some(Duration::ZERO));
    }
}
