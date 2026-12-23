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

/// Returns `true` when a cluster health answer says that the node has found its cluster manager.
#[must_use]
pub fn has_cluster_manager(body: &serde_json::Value) -> bool {
    body.get("discovered_cluster_manager")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
}

/// Probes `GET /` and returns the process exit code: `0` when the node answers `200` or `401`,
/// `1` otherwise (connection error, timeout, any other status).
///
/// With `--joined` it asks `GET /_cluster/health?local=true` instead and succeeds only when the
/// answer is `200` and the node knows its cluster manager; a `401` is not enough then, so the
/// request needs `--user` and `--password-env` when security is on.
pub async fn execute_health_command(args: HealthArgs) -> u8 {
    let basic_auth = match (&args.user, &args.password_env) {
        (Some(user), Some(var)) => std::env::var(var).ok().map(|pass| format!("{user}:{pass}")),
        _ => None,
    };
    let config = HttpClientConfig::new(args.url)
        .with_insecure(args.insecure)
        .with_basic_auth(basic_auth)
        .with_timeout(HEALTH_TIMEOUT);
    let Ok(client) = MigrateHttpClient::new(config) else {
        return 1;
    };
    let path = if args.joined {
        "/_cluster/health?local=true"
    } else {
        "/"
    };
    match tokio::time::timeout(HEALTH_TIMEOUT, client.get_json(path)).await {
        Ok(Ok((status, body))) if args.joined => {
            u8::from(!(status.as_u16() == 200 && has_cluster_manager(&body)))
        }
        Ok(Ok((status, _))) if is_healthy_status(status.as_u16()) => 0,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::{has_cluster_manager, is_healthy_status};

    #[test]
    fn joined_needs_a_discovered_cluster_manager() {
        let found = serde_json::json!({"status": "green", "discovered_cluster_manager": true});
        let waiting = serde_json::json!({"status": "red", "discovered_cluster_manager": false});
        assert!(has_cluster_manager(&found));
        assert!(!has_cluster_manager(&waiting));
        assert!(!has_cluster_manager(&serde_json::json!({})));
    }

    #[test]
    fn only_200_and_401_are_healthy() {
        assert!(is_healthy_status(200));
        assert!(is_healthy_status(401));
        for bad in [0, 204, 302, 403, 404, 500, 503] {
            assert!(!is_healthy_status(bad), "{bad}");
        }
    }
}
