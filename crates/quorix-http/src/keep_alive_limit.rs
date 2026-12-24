//! The `search.max_keep_alive` limit on scroll keep alive values.

use crate::engine::SingleNodeEngine;
use quorix_common::{QuorixError, QuorixResult};

const SETTING: &str = "search.max_keep_alive";
const PIT_SETTING: &str = "point_in_time.max_keep_alive";
const DEFAULT_MAX_MS: u64 = 86_400_000;

fn display(ms: u64) -> String {
    for (unit, suffix) in [
        (86_400_000, "d"),
        (3_600_000, "h"),
        (60_000, "m"),
        (1_000, "s"),
    ] {
        if ms >= unit {
            let whole = ms / unit;
            let tenth = (ms % unit) * 10 / unit;
            return if tenth == 0 {
                format!("{whole}{suffix}")
            } else {
                format!("{whole}.{tenth}{suffix}")
            };
        }
    }
    format!("{ms}ms")
}

/// Refuses a scroll keep alive above the cluster maximum.
pub(crate) fn check_scroll_keep_alive(
    engine: &SingleNodeEngine,
    keep_alive: &str,
) -> QuorixResult<()> {
    check_against(engine, SETTING, keep_alive)
}

/// Refuses a point in time keep alive above `point_in_time.max_keep_alive`.
pub(crate) fn check_pit_keep_alive(
    engine: &SingleNodeEngine,
    keep_alive: &str,
) -> QuorixResult<()> {
    check_against(engine, PIT_SETTING, keep_alive)
}

fn check_against(engine: &SingleNodeEngine, setting: &str, keep_alive: &str) -> QuorixResult<()> {
    let requested = quorix_search::parse_keep_alive(keep_alive).map_err(|_| {
        let name = if setting == PIT_SETTING {
            "keep_alive"
        } else {
            "scroll"
        };
        QuorixError::IllegalArgument {
            reason: format!(
                "failed to parse setting [{name}] with value [{keep_alive}] as a time value: unit is missing or unrecognized"
            ),
        }
    })?;
    let max = engine
        .cluster_setting(setting)
        .and_then(|raw| quorix_search::parse_keep_alive(&raw).ok())
        .unwrap_or(DEFAULT_MAX_MS);
    if requested > max {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Keep alive for request ({}) is too large. It must be less than ({}). This limit can be set by changing the [{setting}] cluster level setting.",
                display(requested),
                display(max)
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::display;

    #[test]
    fn formats_like_time_value() {
        assert_eq!(display(60_000), "1m");
        assert_eq!(display(90_000), "1.5m");
        assert_eq!(display(500), "500ms");
    }
}
