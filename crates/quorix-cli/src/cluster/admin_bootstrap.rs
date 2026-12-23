//! Creates the initial administrator of a cluster once it has a cluster manager.
//!
//! A node that runs alone creates the user while it starts. In a cluster the user is part of the
//! replicated state, so it can only be written after the nodes found each other and one of them
//! leads. The node that leads does it; the others wait until the user shows up in their state.

use std::sync::Arc;
use std::time::Duration;

use quorix_http::SingleNodeEngine;

use super::core::ClusterCore;
use crate::logging::NodeLogger;
use crate::node::bootstrap_initial_admin;

/// How often a node looks whether it leads and whether the user exists.
const POLL: Duration = Duration::from_millis(500);

/// Starts the task that creates the initial administrator. It ends when an internal user exists,
/// when the creation did not need a password, or when the node stops.
pub fn spawn(engine: Arc<SingleNodeEngine>, core: Arc<ClusterCore>, logger: NodeLogger) {
    tokio::spawn(async move {
        let mut failures = 0_u32;
        loop {
            if core.is_shutting_down() || !engine.has_no_internal_users() {
                return;
            }
            if core.is_leader() {
                let (task_engine, task_logger) = (Arc::clone(&engine), logger.clone());
                let result = tokio::task::spawn_blocking(move || {
                    bootstrap_initial_admin(&task_engine, &task_logger)
                })
                .await;
                match result {
                    // Created, or no password was given (the warning is logged).
                    Ok(Ok(())) => return,
                    Ok(Err(err)) => {
                        failures += 1;
                        // Not every failure is the last: the leader may change while it commits.
                        if failures == 1 || failures.is_multiple_of(20) {
                            logger.warn(
                                "cluster",
                                "initial_admin_not_created",
                                &[("error", &err.to_string())],
                            );
                        }
                    }
                    Err(_) => return,
                }
            }
            tokio::time::sleep(POLL).await;
        }
    });
}
