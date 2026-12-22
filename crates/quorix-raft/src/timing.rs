//! Election and heartbeat timing of the Raft group.

use std::sync::Arc;

use openraft::Config;
use quorix_common::{QuorixError, QuorixResult};

/// Heartbeat and election timing in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RaftTimingConfig {
    /// Leader heartbeat interval.
    pub heartbeat_ms: u64,
    /// Lower bound of the randomized election timeout.
    pub election_timeout_min_ms: u64,
    /// Upper bound of the randomized election timeout.
    pub election_timeout_max_ms: u64,
}

impl Default for RaftTimingConfig {
    fn default() -> Self {
        Self {
            heartbeat_ms: 250,
            election_timeout_min_ms: 1_500,
            election_timeout_max_ms: 3_000,
        }
    }
}

impl RaftTimingConfig {
    /// Checks the ordering rules: the heartbeat must be well below the minimum election timeout.
    pub fn validate(&self) -> QuorixResult<()> {
        let bad = |reason: String| Err(QuorixError::IllegalArgument { reason });
        if self.heartbeat_ms == 0 {
            return bad("raft heartbeat must be greater than zero".to_owned());
        }
        if self.election_timeout_min_ms >= self.election_timeout_max_ms {
            return bad(format!(
                "raft election timeout min ({}) must be below max ({})",
                self.election_timeout_min_ms, self.election_timeout_max_ms
            ));
        }
        if self.heartbeat_ms.saturating_mul(2) > self.election_timeout_min_ms {
            return bad(format!(
                "raft heartbeat ({}) must be at most half of the minimum election timeout ({})",
                self.heartbeat_ms, self.election_timeout_min_ms
            ));
        }
        Ok(())
    }

    /// Builds the validated OpenRaft configuration.
    pub fn to_config(&self, cluster_name: &str) -> QuorixResult<Arc<Config>> {
        self.validate()?;
        let config = Config {
            cluster_name: cluster_name.to_owned(),
            heartbeat_interval: self.heartbeat_ms,
            election_timeout_min: self.election_timeout_min_ms,
            election_timeout_max: self.election_timeout_max_ms,
            ..Default::default()
        };
        config
            .validate()
            .map(Arc::new)
            .map_err(|err| QuorixError::IllegalArgument {
                reason: format!("invalid raft configuration: {err}"),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid_and_bad_orders_are_refused() {
        let timing = RaftTimingConfig::default();
        assert!(timing.to_config("c").is_ok());
        let mut bad = timing;
        bad.election_timeout_max_ms = bad.election_timeout_min_ms;
        assert!(bad.validate().is_err());
        let mut bad = timing;
        bad.heartbeat_ms = 800;
        assert!(bad.validate().is_err());
        let mut bad = timing;
        bad.heartbeat_ms = 0;
        assert!(bad.validate().is_err());
    }
}
