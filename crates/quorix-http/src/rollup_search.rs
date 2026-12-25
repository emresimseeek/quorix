//! Searches on rollup target indices: the rewrite to the layout of the rollup documents before
//! the search runs, and the repair of the aggregations after it.

#![deny(unsafe_code)]

use quorix_common::QuorixResult;

use crate::engine::SingleNodeEngine;

/// Entry in the `_source` includes of a search that reads rollup documents as they are. It is part
/// of the body, as in OpenSearch, so that it also reaches the node that holds the index.
const BYPASS_MARKER: &str = "_rollup_internal_bypass_1";

/// Marks the search `body` of a job so that it is not rewritten for rollup indices. The answer
/// then holds no document sources.
pub(crate) fn mark_unrewritten(body: &mut serde_json::Value) {
    if let Some(map) = body.as_object_mut() {
        map.insert(
            "_source".to_owned(),
            serde_json::json!({"includes": [BYPASS_MARKER]}),
        );
    }
}

#[cfg(all(
    any(feature = "all-plugins", feature = "plugin-ism"),
    any(feature = "all-plugins", feature = "plugin-rollups")
))]
fn is_marked(body: &serde_json::Value) -> bool {
    body.pointer("/_source/includes")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|list| list.iter().any(|entry| entry == BYPASS_MARKER))
}

const ROLLUP_SETTING: &str = "index.plugins.rollup_index";

impl SingleNodeEngine {
    /// Whether the index `name` carries the rollup setting.
    pub(crate) fn is_flagged_rollup_index(&self, name: &str) -> bool {
        self.metadata_store()
            .current_state()
            .index_by_name(name)
            .is_some_and(|meta| {
                meta.settings
                    .extra
                    .get(ROLLUP_SETTING)
                    .is_some_and(|value| value == "true")
            })
    }

    /// Whether any index carries the rollup setting. The indices are scanned once per version of
    /// the cluster state, not once per search.
    pub(crate) fn has_rollup_flag(&self) -> bool {
        use std::sync::atomic::Ordering;
        let state = self.metadata_store().current_state();
        let version = state.state_version.saturating_add(1) << 1;
        let seen = self.rollup_flag_seen.load(Ordering::Relaxed);
        if seen & !1 == version {
            return seen & 1 == 1;
        }
        let any = state.indices.iter().any(|(_, meta)| {
            meta.settings
                .extra
                .get(ROLLUP_SETTING)
                .is_some_and(|value| value == "true")
        });
        self.rollup_flag_seen
            .store(version | u64::from(any), Ordering::Relaxed);
        any
    }
}

/// A search after the rollup rewrite.
#[derive(Debug, Default)]
pub(crate) struct Prepared {
    /// The rewritten body; `None` when the search is not on a rollup index.
    pub(crate) body: Option<Vec<u8>>,
    #[cfg(all(
        any(feature = "all-plugins", feature = "plugin-ism"),
        any(feature = "all-plugins", feature = "plugin-rollups")
    ))]
    plan: Option<quorix_plugins::rollups::search::SearchPlan>,
}

#[cfg(not(all(
    any(feature = "all-plugins", feature = "plugin-ism"),
    any(feature = "all-plugins", feature = "plugin-rollups")
)))]
pub(crate) fn prepare(
    _engine: &SingleNodeEngine,
    _expr: Option<&str>,
    _body: &[u8],
    _params: &std::collections::BTreeMap<String, String>,
    _ignore: bool,
    _allow: bool,
) -> QuorixResult<Prepared> {
    Ok(Prepared::default())
}

#[cfg(not(all(
    any(feature = "all-plugins", feature = "plugin-ism"),
    any(feature = "all-plugins", feature = "plugin-rollups")
)))]
pub(crate) fn finish(_prepared: &Prepared, _aggregations: &mut Option<String>) {}

/// Rewrites `body` when it searches rollup indices. A search that mixes rollup and other indices,
/// or that a rollup cannot answer, fails on the shards of the rollup index as in OpenSearch.
#[cfg(all(
    any(feature = "all-plugins", feature = "plugin-ism"),
    any(feature = "all-plugins", feature = "plugin-rollups")
))]
pub(crate) fn prepare(
    engine: &SingleNodeEngine,
    expr: Option<&str>,
    body: &[u8],
    params: &std::collections::BTreeMap<String, String>,
    ignore: bool,
    allow: bool,
) -> QuorixResult<Prepared> {
    use quorix_common::QuorixError;

    let Some(rollups) = engine
        .ism_backend()
        .jobs()
        .map(|jobs| jobs.rollups.rollup_engine())
    else {
        return Ok(Prepared::default());
    };
    let jobs = rollups.list_jobs();
    let flagged = engine.has_rollup_flag();
    if jobs.is_empty() && !flagged {
        return Ok(Prepared::default());
    }
    let targets = engine.resolve_search_targets(expr, ignore, allow)?.indices;
    let mut by_target: Vec<Vec<&quorix_plugins::RollupJob>> = Vec::with_capacity(targets.len());
    for target in &targets {
        let mut owners = Vec::new();
        for job in &jobs {
            let names = engine
                .resolve_indices(Some(&job.target_index), true, true)
                .unwrap_or_default();
            if names.iter().any(|name| name == target) {
                owners.push(job);
            }
        }
        by_target.push(owners);
    }
    // An index that carries the rollup setting without a job has no layout to search.
    let without_job = targets
        .iter()
        .zip(&by_target)
        .position(|(target, owners)| owners.is_empty() && engine.is_flagged_rollup_index(target));
    if without_job.is_none() && by_target.iter().all(Vec::is_empty) {
        return Ok(Prepared::default());
    }
    let mut parsed: serde_json::Value = if body.iter().all(u8::is_ascii_whitespace) {
        serde_json::json!({})
    } else if let Ok(parsed) = serde_json::from_slice(body) {
        parsed
    } else {
        // The search parser reports the broken body.
        return Ok(Prepared::default());
    };
    if is_marked(&parsed) {
        return Ok(Prepared::default());
    }
    let refuse = |index: &str, reason: &str| {
        let failure = engine.shard_failure(
            index,
            QuorixError::IllegalArgument {
                reason: reason.to_owned(),
            },
        );
        crate::engine::failed_phase(1, vec![failure])
    };
    if let Some(position) = without_job {
        return Err(refuse(
            &targets[position],
            "No rollup job associated with target_index",
        ));
    }
    if let Some(position) = by_target.iter().position(Vec::is_empty) {
        return Err(refuse(
            &targets[position],
            "Not all indices have rollup job",
        ));
    }
    let mut owners: Vec<quorix_plugins::RollupJob> = Vec::new();
    for job in by_target.iter().flatten() {
        if !owners.iter().any(|owner| owner.id == job.id) {
            owners.push((*job).clone());
        }
    }
    // The `size` of the URL wins over the one of the body.
    if let (Some(size), Some(map)) = (
        params.get("size").and_then(|text| text.parse::<i64>().ok()),
        parsed.as_object_mut(),
    ) {
        map.insert("size".to_owned(), serde_json::json!(size));
    }
    match quorix_plugins::rollups::search::plan_search(&owners, &parsed) {
        Ok(plan) => Ok(Prepared {
            body: Some(plan.body.to_string().into_bytes()),
            plan: Some(plan),
        }),
        Err(reason) => Err(refuse(&targets[0], &reason)),
    }
}

/// Puts the aggregations of the answer into the form the original search asked for.
#[cfg(all(
    any(feature = "all-plugins", feature = "plugin-ism"),
    any(feature = "all-plugins", feature = "plugin-rollups")
))]
pub(crate) fn finish(prepared: &Prepared, aggregations: &mut Option<String>) {
    let (Some(plan), Some(text)) = (&prepared.plan, aggregations.as_mut()) else {
        return;
    };
    let Ok(mut value) = serde_json::from_str::<serde_json::Value>(text) else {
        return;
    };
    quorix_plugins::rollups::search::repair_aggregations(&mut value, plan);
    if let Ok(repaired) = quorix_agg::write_in_order_of(text, &value) {
        *text = repaired;
    }
}
