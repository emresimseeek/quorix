//! The user a job of index state management or snapshot management acts for. The definition of
//! the job stores the user; here the permissions of that user are rebuilt from the current roles
//! and checked before the job touches an index or the cluster.

#![deny(unsafe_code)]

use quorix_common::{QuorixError, SecurityContext};
use quorix_plugins::{JobUser, acting_user};

use crate::engine::SingleNodeEngine;

/// The user with the permissions that the roles of the node give now.
pub(crate) fn security_of(engine: &SingleNodeEngine, user: &JobUser) -> SecurityContext {
    let mut identity = quorix_security::UserIdentity::new(user.name.clone())
        .with_backend_roles(user.backend_roles.clone());
    identity.attributes.clone_from(&user.attributes);
    let access = engine
        .security_config_store()
        .access_for(identity, &user.roles);
    user.to_security().with_access(access)
}

fn denied(err: QuorixError) -> String {
    match err {
        QuorixError::Forbidden { reason } => reason,
        other => other.to_string(),
    }
}

/// Whether `user` may run `action` on `index`.
pub(crate) fn may_index(
    engine: &SingleNodeEngine,
    user: &JobUser,
    action: &str,
    index: &str,
) -> bool {
    let names = engine.access_names(index);
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    security_of(engine, user).allows_index(action, &names)
}

/// Fails with the reason of a refusal unless the user of the job on this thread may run `action`
/// on `index`. A job without a user is not limited.
pub(crate) fn check_index(
    engine: &SingleNodeEngine,
    action: &str,
    index: &str,
) -> Result<(), String> {
    let Some(user) = acting_user() else {
        return Ok(());
    };
    let names = engine.access_names(index);
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    security_of(engine, &user)
        .check_index(action, &names)
        .map_err(denied)
}

/// Fails with the reason of a refusal unless the user of the job on this thread may run the
/// cluster `action`.
pub(crate) fn check_cluster(engine: &SingleNodeEngine, action: &str) -> Result<(), String> {
    let Some(user) = acting_user() else {
        return Ok(());
    };
    security_of(engine, &user)
        .check_cluster(action)
        .map_err(denied)
}
