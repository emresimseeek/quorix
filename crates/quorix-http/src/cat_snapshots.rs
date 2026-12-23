//! `_cat/snapshots`: one row per snapshot of the named repositories, read from the manifests.

use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_plugins::{RepositoryError, SnapshotError};

use crate::cat_list::{COLS_CAT_SNAPSHOTS, RenderedTable, TabularOptions, render_table};
use crate::engine::SingleNodeEngine;
use crate::server::HttpRequestContext;

fn missing(repo: &str) -> QuorixError {
    QuorixError::ResourceNotFound {
        resource_type: "repository".to_owned(),
        resource_id: repo.to_owned(),
        reason: format!("[{repo}] missing"),
    }
}

/// The table of `_cat/snapshots[/{repository}]`.
pub(crate) async fn cat_snapshots(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    opts: &TabularOptions,
    sec: &SecurityContext,
) -> QuorixResult<RenderedTable> {
    let snapshots = engine.snapshot_engine();
    let named = ctx
        .matched
        .param("repository")
        .filter(|r| !matches!(*r, "" | "_all" | "*"));
    let repos: Vec<String> = match named {
        Some(list) => list.split(',').map(|r| r.trim().to_owned()).collect(),
        None => snapshots
            .repositories()
            .list()
            .into_iter()
            .map(|r| r.name)
            .collect(),
    };
    let ignore_unavailable = ctx
        .query
        .extra
        .get("ignore_unavailable")
        .is_some_and(|v| v.is_empty() || v == "true");
    let mut found = Vec::new();
    for repo in &repos {
        match snapshots.get_snapshots(repo, "_all").await {
            Ok(list) => found.extend(list),
            Err(SnapshotError::Repository(RepositoryError::Missing(_))) if !ignore_unavailable => {
                return Err(missing(repo));
            }
            Err(SnapshotError::Repository(RepositoryError::Missing(_))) => {}
            Err(err) => {
                return Err(QuorixError::Generic {
                    reason: err.to_string(),
                });
            }
        }
    }
    found.sort_by(|a, b| {
        a.end_time_in_millis
            .cmp(&b.end_time_in_millis)
            .then_with(|| a.snapshot.cmp(&b.snapshot))
    });
    let rows = found
        .iter()
        .map(|m| m.cat_row()[..11].to_vec())
        .collect::<Vec<_>>();
    render_table(COLS_CAT_SNAPSHOTS, rows, opts, sec, None)
}
