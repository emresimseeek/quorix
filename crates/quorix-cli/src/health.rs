//! `quorix health`: a tiny probe for container health checks (the runtime image has no `curl`).

use std::time::Duration;

use crate::config::HealthArgs;
use crate::migrate::{HttpClientConfig, MigrateHttpClient};

/// Overall time budget of one probe.
const HEALTH_TIMEOUT: Duration = Duration::from_secs(3);

/// Returns `true` for the statuses that prove a node is up: `200`, or `401` when security is on.
#[must_use]
pub const fn is_healthy_status(status: u16) -> bool {
    status == 200 || status == 401
}

/// Probes `GET /` and returns the process exit code: `0` when the node answers `200` or `401`,
/// `1` otherwise (connection error, timeout, any other status).
pub async fn execute_health_command(args: HealthArgs) -> u8 {
    let config = HttpClientConfig::new(args.url)
        .with_insecure(args.insecure)
        .with_timeout(HEALTH_TIMEOUT);
    let Ok(client) = MigrateHttpClient::new(config) else {
        return 1;
    };
    match tokio::time::timeout(HEALTH_TIMEOUT, client.get_json("/")).await {
        Ok(Ok((status, _))) if is_healthy_status(status.as_u16()) => 0,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::is_healthy_status;

    #[test]
    fn only_200_and_401_are_healthy() {
        assert!(is_healthy_status(200));
        assert!(is_healthy_status(401));
        for bad in [0, 204, 302, 403, 404, 500, 503] {
            assert!(!is_healthy_status(bad), "{bad}");
        }
    }
}
