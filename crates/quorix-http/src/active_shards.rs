//! `wait_for_active_shards` on a node that holds no copy of an index but the primary.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use quorix_common::{QuorixError, QuorixResult};

use crate::async_search::TimeValue;

/// Time a write waits for its active copies when the request names no `timeout`.
pub(crate) const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_secs(60);

/// Most writes that wait for copies at once; the others fail without waiting, so that requests
/// cannot hold all threads of the node.
const MAX_WAITERS: usize = 32;

static WAITERS: AtomicUsize = AtomicUsize::new(0);

/// A wanted number of active copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wanted {
    Count(u64),
    All,
}

fn parse(raw: &str) -> QuorixResult<Wanted> {
    if raw == "all" {
        return Ok(Wanted::All);
    }
    let count: i64 = raw.parse().map_err(|_| QuorixError::IllegalArgument {
        reason: format!("cannot parse ActiveShardCount[{raw}]"),
    })?;
    u64::try_from(count)
        .map(Wanted::Count)
        .map_err(|_| QuorixError::IllegalArgument {
            reason: "shard count cannot be a negative value".to_owned(),
        })
}

/// The copies a write needs: its own value, else the setting of the index; `None` when the
/// primary alone is enough.
fn needed(
    request: Option<&str>,
    setting: Option<&str>,
    replicas: u64,
) -> QuorixResult<Option<u64>> {
    let wanted = match (request, setting) {
        (Some(raw), _) => Some(parse(raw)?),
        (None, Some(raw)) => parse(raw).ok(),
        (None, None) => None,
    };
    let count = match wanted {
        None => return Ok(None),
        Some(Wanted::All) => 1 + replicas,
        Some(Wanted::Count(n)) => n,
    };
    Ok((count > 1).then_some(count))
}

/// Checks the copies of `index`, which are the primary alone. A value that cannot be met waits
/// for `timeout` and then fails with `unavailable_shards_exception`.
pub(crate) fn wait_for_local_copies(
    index: &str,
    request: Option<&str>,
    setting: Option<&str>,
    replicas: u64,
    timeout: Duration,
) -> QuorixResult<()> {
    let Some(needed) = needed(request, setting, replicas)? else {
        return Ok(());
    };
    let shown = request.or(setting).unwrap_or_default();
    let limit = TimeValue::from_millis(i64::try_from(timeout.as_millis()).unwrap_or(i64::MAX));
    let error = || QuorixError::UnavailableShards {
        index: index.to_owned(),
        index_uuid: None,
        shard: None,
        reason: format!(
            "[{index}][0] Not enough active copies to meet shard count of [{shown}] (have 1, needed {needed}). Timeout: [{}], request: [BulkShardRequest [[{index}][0]]]",
            limit.display()
        ),
    };
    if WAITERS.fetch_add(1, Ordering::AcqRel) < MAX_WAITERS {
        std::thread::sleep(timeout);
    }
    WAITERS.fetch_sub(1, Ordering::AcqRel);
    Err(error())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_value_above_one_needs_other_copies() {
        assert_eq!(needed(None, None, 5).unwrap(), None);
        assert_eq!(needed(Some("1"), None, 5).unwrap(), None);
        assert_eq!(needed(Some("4"), None, 5).unwrap(), Some(4));
        assert_eq!(needed(Some("all"), None, 0).unwrap(), None);
        assert_eq!(needed(Some("all"), None, 2).unwrap(), Some(3));
        assert_eq!(needed(None, Some("2"), 1).unwrap(), Some(2));
        assert_eq!(needed(Some("1"), Some("2"), 1).unwrap(), None);
    }

    #[test]
    fn bad_values_are_refused() {
        assert!(needed(Some("most"), None, 1).is_err());
        assert!(needed(Some("-1"), None, 1).is_err());
        assert_eq!(needed(None, Some("most"), 1).unwrap(), None);
    }

    #[test]
    fn a_met_value_does_not_wait() {
        let met = wait_for_local_copies("i", Some("1"), None, 5, Duration::from_secs(3600));
        assert!(met.is_ok());
    }
}
