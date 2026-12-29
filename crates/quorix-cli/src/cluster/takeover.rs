//! Takes the metadata of a node that ran alone over into the cluster it founds.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use quorix_common::{
    AliasAction, ClusterState, ClusterStateDelta, IndexUuid, LocalWalMetadataStore, MetadataStore,
    QuorixError, QuorixResult, ShardKey,
};

use super::core::ClusterCore;
use super::identity::write_atomic;

/// Metadata file of a node that ran alone.
pub const LOCAL_METADATA_FILE: &str = "metadata.qwal";
/// Key of the transient cluster settings among the custom documents of the state.
const TRANSIENT_SETTINGS_KEY: &str = "cluster_settings/transient";
/// Kind of plugin state documents applied after indices and data streams exist.
const PLUGIN_STATE_KIND: &str = "plugin_state";
const ADOPTED_MARKER: &str = "standalone_adopted";
const ADOPTED_SUFFIX: &str = "adopted";

/// Path of the metadata file of a node that ran alone.
#[must_use]
pub fn local_metadata_path(state_dir: &Path) -> PathBuf {
    state_dir.join(LOCAL_METADATA_FILE)
}

/// `true` while the directory holds metadata of a standalone run that no cluster has taken over.
#[must_use]
pub fn has_untaken_metadata(state_dir: &Path) -> bool {
    local_metadata_path(state_dir).exists() && !state_dir.join(ADOPTED_MARKER).exists()
}

/// Text of the refusal to start a clustered node on a standalone data directory.
#[must_use]
pub fn refusal_text(state_dir: &Path) -> String {
    format!(
        "the data directory holds the metadata of a node that ran alone ({}); only the node that \
         founds the cluster (the first of cluster.initial_cluster_manager_nodes) takes it over. \
         Start this node on an empty data directory so that it joins with the data of the \
         cluster, or move the file away to discard that metadata",
        local_metadata_path(state_dir).display()
    )
}

/// Reads the standalone metadata of a directory.
pub fn read_local_state(
    state_dir: &Path,
    cluster_uuid: IndexUuid,
    cluster_name: &str,
) -> QuorixResult<ClusterState> {
    let store = LocalWalMetadataStore::open(
        local_metadata_path(state_dir),
        cluster_uuid,
        cluster_name.to_owned(),
    )?;
    Ok((*store.current_state()).clone())
}

/// The changes that rebuild the configuration, indices, and data streams of `state` in a new
/// cluster.
pub fn takeover_deltas(state: &ClusterState) -> QuorixResult<Vec<ClusterStateDelta>> {
    takeover_deltas_with_terms(state, &BTreeMap::new())
}

fn takeover_primary_terms(
    meta: &quorix_common::IndexMetadata,
    commit_terms: &BTreeMap<IndexUuid, Vec<u64>>,
) -> Vec<u64> {
    let mut primary_terms: Vec<u64> = (0..meta.unit_count())
        .map(|unit| {
            let state_term = meta.unit_allocation(unit).map_or(0, |a| a.primary_term);
            let disk_term = commit_terms
                .get(&meta.uuid)
                .and_then(|v| v.get(unit as usize))
                .copied()
                .unwrap_or(0);
            state_term.max(disk_term)
        })
        .collect();
    if primary_terms.iter().all(|&t| t <= 1) {
        primary_terms.clear();
    }
    primary_terms
}

fn is_data_stream_delta(delta: &ClusterStateDelta) -> bool {
    matches!(
        delta,
        ClusterStateDelta::CreateDataStream { .. }
            | ClusterStateDelta::CreateSplitDataStream { .. }
            | ClusterStateDelta::RolloverDataStream { .. }
            | ClusterStateDelta::RolloverSplitDataStream { .. }
    )
}

fn data_stream_backing_matches(
    state: &ClusterState,
    stream: &str,
    expected_gen: u64,
    backing_name: &str,
    backing_uuid: IndexUuid,
    first_only: bool,
) -> bool {
    let Some(existing) = state.data_stream(stream) else {
        return false;
    };
    if !state
        .index_by_uuid(&backing_uuid)
        .is_some_and(|meta| meta.name == backing_name)
    {
        return false;
    }
    if first_only {
        return existing.backing_indices.first().map(String::as_str) == Some(backing_name);
    }
    let Some(offset) = existing
        .generation
        .checked_sub(expected_gen)
        .and_then(|diff| usize::try_from(diff).ok())
    else {
        return false;
    };
    existing
        .backing_indices
        .len()
        .checked_sub(offset.saturating_add(1))
        .and_then(|idx| existing.backing_indices.get(idx))
        .is_some_and(|name| name == backing_name)
}

fn data_stream_delta_already_applied(state: &ClusterState, delta: &ClusterStateDelta) -> bool {
    match delta {
        ClusterStateDelta::CreateDataStream {
            data_stream,
            backing_uuid,
            ..
        }
        | ClusterStateDelta::CreateSplitDataStream {
            data_stream,
            backing_uuid,
            ..
        } => data_stream.backing_indices.first().is_some_and(|name| {
            data_stream_backing_matches(
                state,
                &data_stream.name,
                data_stream.generation,
                name,
                *backing_uuid,
                true,
            )
        }),
        ClusterStateDelta::RolloverDataStream {
            name,
            expected_generation,
            new_backing_index,
            new_backing_uuid,
            ..
        }
        | ClusterStateDelta::RolloverSplitDataStream {
            name,
            expected_generation,
            new_backing_index,
            new_backing_uuid,
            ..
        } => expected_generation.checked_add(1).is_some_and(|target| {
            data_stream_backing_matches(
                state,
                name,
                target,
                new_backing_index,
                *new_backing_uuid,
                false,
            )
        }),
        _ => false,
    }
}

/// Like [`takeover_deltas`], preserving per-unit primary terms above `1` from `commit_terms`
/// or from `state` so restored or cloned standalone indices and data stream backing indices keep
/// their term in the cluster.
pub fn takeover_deltas_with_terms(
    state: &ClusterState,
    commit_terms: &BTreeMap<IndexUuid, Vec<u64>>,
) -> QuorixResult<Vec<ClusterStateDelta>> {
    let mut streams: Vec<_> = state.data_streams.values().collect();
    streams.sort_by(|a, b| a.name.cmp(&b.name));
    let mut backing_names = std::collections::BTreeSet::new();
    let mut stream_backings = Vec::with_capacity(streams.len());
    for ds in &streams {
        if ds.backing_indices.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("data stream [{}] has no backing indices", ds.name),
            });
        }
        let write_index = ds.current_write_index();
        let mut live = Vec::with_capacity(ds.backing_indices.len());
        for backing in &ds.backing_indices {
            if !backing_names.insert(backing.as_str()) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "backing index [{backing}] is listed more than once across data streams"
                    ),
                });
            }
            match state.index_by_name(backing) {
                Some(meta) => live.push(meta),
                None if Some(backing.as_str()) == write_index => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "data stream [{}] write index [{backing}] is missing from metadata",
                            ds.name
                        ),
                    });
                }
                // Historical backing indices can be deleted without rewriting `backing_indices`.
                None => {}
            }
        }
        if live.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("data stream [{}] has no live backing indices", ds.name),
            });
        }
        let live_count = live.len() as u64;
        if ds.generation < live_count {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "data stream [{}] generation [{}] is smaller than its [{live_count}] backing indices",
                    ds.name, ds.generation
                ),
            });
        }
        stream_backings.push((ds, live));
    }

    let mut deltas = Vec::new();
    let mut names: Vec<_> = state.component_templates.keys().cloned().collect();
    names.sort();
    for name in names {
        deltas.push(ClusterStateDelta::PutComponentTemplate(
            (*state.component_templates[&name]).clone(),
        ));
    }
    let mut names: Vec<_> = state.index_templates.keys().cloned().collect();
    names.sort();
    for name in names {
        deltas.push(ClusterStateDelta::PutIndexTemplate(
            (*state.index_templates[&name]).clone(),
        ));
    }
    let mut names: Vec<_> = state.legacy_templates.keys().cloned().collect();
    names.sort();
    for name in names {
        deltas.push(ClusterStateDelta::PutLegacyTemplate(
            (*state.legacy_templates[&name]).clone(),
        ));
    }
    let mut names: Vec<_> = state.ingest_pipelines.keys().cloned().collect();
    names.sort();
    for name in names {
        deltas.push(ClusterStateDelta::PutIngestPipeline(
            (*state.ingest_pipelines[&name]).clone(),
        ));
    }
    let mut keys: Vec<_> = state.custom.keys().cloned().collect();
    keys.sort();
    let mut plugin_states = Vec::new();
    for key in keys {
        // Transient settings end when the cluster they belonged to ends.
        if key == TRANSIENT_SETTINGS_KEY {
            continue;
        }
        let Some((kind, id)) = key.split_once('/') else {
            continue;
        };
        let delta = ClusterStateDelta::PutCustom {
            kind: kind.to_owned(),
            id: id.to_owned(),
            value: (*state.custom[&key]).clone(),
        };
        // Restore plugin state (such as ISM managed indices) after indices and data streams exist.
        if kind == PLUGIN_STATE_KIND {
            plugin_states.push(delta);
        } else {
            deltas.push(delta);
        }
    }
    let mut indices: Vec<_> = state
        .indices
        .values()
        .filter(|meta| !backing_names.contains(meta.name.as_str()))
        .collect();
    indices.sort_by(|a, b| a.name.cmp(&b.name));
    for meta in indices {
        let primary_terms = takeover_primary_terms(meta, commit_terms);
        if meta.is_split() {
            deltas.push(ClusterStateDelta::CreateSplitIndex {
                uuid: meta.uuid,
                name: meta.name.clone(),
                settings: meta.settings.clone(),
                mapping: meta.mapping.clone(),
                primary_terms,
            });
        } else {
            deltas.push(ClusterStateDelta::CreateIndex {
                uuid: meta.uuid,
                name: meta.name.clone(),
                settings: meta.settings.clone(),
                mapping: meta.mapping.clone(),
                shards: Vec::new(),
                primary_terms,
            });
        }
    }
    for (ds, live) in stream_backings {
        let initial_generation = ds.generation - (live.len() as u64 - 1);
        let first_meta = live[0];
        let first_ds = quorix_common::DataStreamMetadata {
            name: ds.name.clone(),
            timestamp_field: ds.timestamp_field.clone(),
            generation: initial_generation,
            backing_indices: vec![first_meta.name.clone()],
            template: ds.template.clone(),
            hidden: ds.hidden,
            allow_custom_routing: ds.allow_custom_routing,
            created_at_ms: ds.created_at_ms,
        };
        let primary_terms = takeover_primary_terms(first_meta, commit_terms);
        if first_meta.is_split() {
            deltas.push(ClusterStateDelta::CreateSplitDataStream {
                data_stream: first_ds,
                backing_uuid: first_meta.uuid,
                settings: first_meta.settings.clone(),
                mapping: first_meta.mapping.clone(),
                primary_terms,
            });
        } else {
            deltas.push(ClusterStateDelta::CreateDataStream {
                data_stream: first_ds,
                backing_uuid: first_meta.uuid,
                settings: first_meta.settings.clone(),
                mapping: first_meta.mapping.clone(),
                shards: Vec::new(),
                primary_terms,
            });
        }
        for (offset, meta) in live.iter().enumerate().skip(1) {
            let expected_generation = initial_generation + (offset as u64 - 1);
            let primary_terms = takeover_primary_terms(meta, commit_terms);
            if meta.is_split() {
                deltas.push(ClusterStateDelta::RolloverSplitDataStream {
                    name: ds.name.clone(),
                    expected_generation,
                    new_backing_index: meta.name.clone(),
                    new_backing_uuid: meta.uuid,
                    settings: meta.settings.clone(),
                    mapping: meta.mapping.clone(),
                    primary_terms,
                });
            } else {
                deltas.push(ClusterStateDelta::RolloverDataStream {
                    name: ds.name.clone(),
                    expected_generation,
                    new_backing_index: meta.name.clone(),
                    new_backing_uuid: meta.uuid,
                    settings: meta.settings.clone(),
                    mapping: meta.mapping.clone(),
                    shards: Vec::new(),
                    primary_terms,
                });
            }
        }
    }
    let mut actions = Vec::new();
    let mut aliases: Vec<_> = state.aliases.iter().collect();
    aliases.sort_by(|a, b| a.0.cmp(b.0));
    for (alias, bindings) in aliases {
        for (index, definition) in bindings.iter() {
            actions.push(AliasAction::Add {
                index: index.clone(),
                alias: alias.clone(),
                definition: definition.clone(),
            });
        }
    }
    if !actions.is_empty() {
        deltas.push(ClusterStateDelta::UpdateAliases { actions });
    }
    deltas.extend(plugin_states);
    Ok(deltas)
}

/// Reads and validates the standalone metadata of a directory without changing cluster state.
pub fn check_metadata(
    state_dir: &Path,
    cluster_uuid: IndexUuid,
    cluster_name: &str,
) -> QuorixResult<()> {
    let local = read_local_state(state_dir, cluster_uuid, cluster_name)?;
    takeover_deltas(&local)?;
    Ok(())
}

/// Checks before committing any change that every index the takeover would create gets its
/// primary on `me` when other data nodes are already in the cluster state.
pub fn ensure_takeover_safe(
    state: &ClusterState,
    me: &quorix_common::NodeId,
    deltas: &[ClusterStateDelta],
) -> QuorixResult<()> {
    if !state.node(me).is_some_and(|node| node.present) {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "node [{me}] is not present in the cluster state yet; keeping the standalone \
                 metadata untouched"
            ),
        });
    }
    // Without the data role the index would wait for the first data node, which has no documents.
    if !state.node(me).is_some_and(|node| node.is_data())
        && deltas.iter().any(|delta| {
            matches!(
                delta,
                ClusterStateDelta::CreateIndex { .. } | ClusterStateDelta::CreateSplitIndex { .. }
            ) || is_data_stream_delta(delta)
        })
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "node [{me}] holds the documents of a node that ran alone but has no data role; \
                 give it the data role until its indices have copies on other nodes"
            ),
        });
    }
    if let Some(required) = deltas
        .iter()
        .filter_map(ClusterStateDelta::required_placement_version)
        .find(|&required| required > state.placement_version)
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "refusing to take over standalone indices requiring placement version [{required}] while cluster runs [{}]; keeping the standalone metadata file untouched",
                state.placement_version
            ),
        });
    }
    let check_placement = state
        .nodes
        .values()
        .any(|node| node.id != *me && node.is_data());
    let mut simulated = state.clone();
    for delta in deltas {
        let is_stream = is_data_stream_delta(delta);
        if is_stream && data_stream_delta_already_applied(&simulated, delta) {
            continue;
        }
        let create_target = match delta {
            ClusterStateDelta::CreateIndex { uuid, name, .. }
            | ClusterStateDelta::CreateSplitIndex { uuid, name, .. } => {
                Some((*uuid, name.as_str()))
            }
            ClusterStateDelta::CreateDataStream {
                data_stream,
                backing_uuid,
                ..
            }
            | ClusterStateDelta::CreateSplitDataStream {
                data_stream,
                backing_uuid,
                ..
            } => Some((
                *backing_uuid,
                data_stream
                    .backing_indices
                    .first()
                    .map_or(data_stream.name.as_str(), String::as_str),
            )),
            ClusterStateDelta::RolloverDataStream {
                new_backing_index,
                new_backing_uuid,
                ..
            }
            | ClusterStateDelta::RolloverSplitDataStream {
                new_backing_index,
                new_backing_uuid,
                ..
            } => Some((*new_backing_uuid, new_backing_index.as_str())),
            _ => None,
        };
        match simulated.apply_delta_pure(delta.clone()) {
            Ok(transition) => {
                if check_placement
                    && let Some((uuid, name)) = create_target
                    && transition.mutated
                {
                    let Some(meta) = transition.next_state.index_by_uuid(&uuid) else {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "refusing to take over standalone metadata: index [{name}] would \
                                 place its primary on [none] instead of [{me}] because other \
                                 data nodes are already in the cluster; keeping the standalone \
                                 metadata file untouched"
                            ),
                        });
                    };
                    for shard in 0..meta.unit_count() {
                        let primary = meta
                            .unit_allocation(shard)
                            .and_then(|alloc| alloc.primary.as_ref());
                        if primary != Some(me) {
                            let placed = primary.map_or("none", quorix_common::NodeId::as_str);
                            return Err(QuorixError::IllegalArgument {
                                reason: format!(
                                    "refusing to take over standalone metadata: index [{name}] \
                                     shard [{shard}] would place its primary on [{placed}] \
                                     instead of [{me}] because other data nodes are already in \
                                     the cluster; keeping the standalone metadata file untouched"
                                ),
                            });
                        }
                    }
                }
                simulated = transition.next_state;
            }
            // Data stream collisions refuse takeover so a rollover never attaches to another
            // stream with the same name. Plain indices keep skipping ResourceAlreadyExists.
            Err(QuorixError::ResourceAlreadyExists { .. }) if !is_stream => {}
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

/// Commits the standalone metadata of this node into the cluster, through the leader.
///
/// The file is renamed only after every change was committed, so a crash in between repeats
/// the takeover (the membership keeper tries again while the file is there); creating an index
/// that exists already changes nothing.
pub async fn run(core: &ClusterCore) -> QuorixResult<usize> {
    // Share the membership lock with `handle_join` so no node can pass the join gate while
    // standalone metadata is being checked and committed.
    let _guard = core.membership_lock.lock().await;
    let state_dir = core.state_dir.clone();
    if !has_untaken_metadata(&state_dir) {
        return Ok(0);
    }
    let uuid = core.own_cluster_uuid;
    let name = core.settings.cluster_name.clone();
    let dir = state_dir.clone();
    let path_data = core.path_data.clone();
    let (local, commit_terms) = tokio::task::spawn_blocking(move || {
        let local = read_local_state(&dir, uuid, &name)?;
        let mut commit_terms = BTreeMap::new();
        for meta in local.indices.values() {
            let terms: Vec<u64> = (0..meta.unit_count())
                .map(|unit| {
                    let shard_dir = crate::config::stripe_shard_dir(
                        &path_data,
                        &meta.name,
                        ShardKey::new(meta.uuid, unit),
                    );
                    crate::recovery_files::latest_commit_primary_term(
                        &shard_dir,
                        *meta.uuid.as_bytes(),
                    )
                })
                .collect();
            commit_terms.insert(meta.uuid, terms);
        }
        Ok::<_, QuorixError>((local, commit_terms))
    })
    .await
    .map_err(|err| QuorixError::Internal {
        reason: format!("reading the standalone metadata failed: {err}"),
        caused_by: None,
    })??;
    let deltas = takeover_deltas_with_terms(&local, &commit_terms)?;
    let state = core.state();
    if state
        .nodes
        .values()
        .all(|node| node.placement_version >= quorix_common::PLACEMENT_VERSION)
        && (state.placement_version < quorix_common::PLACEMENT_VERSION
            || state
                .nodes
                .values()
                .any(|node| node.present && node.process_id.is_empty()))
    {
        return Err(QuorixError::ServiceUnavailable {
            reason: "waiting for placement version 1 before taking over standalone metadata"
                .to_owned(),
        });
    }
    ensure_takeover_safe(&state, &core.node_id, &deltas)?;
    let count = deltas.len();
    for delta in deltas {
        let is_stream = is_data_stream_delta(&delta);
        if is_stream && data_stream_delta_already_applied(&core.state(), &delta) {
            continue;
        }
        let committed = core
            .raft
            .apply_delta_at_leader(delta, &core.forwarder, core.settings.manager_timeout)
            .await;
        match committed {
            Ok(_) => {}
            Err(QuorixError::ResourceAlreadyExists { .. }) if !is_stream => {}
            Err(err) => return Err(err),
        }
    }
    write_atomic(&state_dir.join(ADOPTED_MARKER), b"1")?;
    let from = local_metadata_path(&state_dir);
    let to = from.with_extension(format!("qwal.{ADOPTED_SUFFIX}"));
    std::fs::rename(from, to)?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{IndexSettings, IndexUuid, OsRng};

    #[test]
    fn takeover_rebuilds_plain_indices() {
        let uuid = IndexUuid::generate(&mut OsRng::new());
        let state = ClusterState::empty(uuid, "c");
        let index_uuid = IndexUuid::generate(&mut OsRng::new());
        let state = state
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                uuid: index_uuid,
                name: "logs".to_owned(),
                settings: IndexSettings::default(),
                mapping: Default::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create")
            .next_state;
        let deltas = takeover_deltas(&state).expect("deltas");
        assert_eq!(deltas.len(), 1);
        assert!(
            matches!(&deltas[0], ClusterStateDelta::CreateIndex { name, .. } if name == "logs")
        );
    }

    #[test]
    fn transient_settings_are_not_taken_over() {
        let uuid = IndexUuid::generate(&mut OsRng::new());
        let mut state = ClusterState::empty(uuid, "c");
        for id in ["persistent", "transient"] {
            state = state
                .apply_delta_pure(ClusterStateDelta::PutCustom {
                    kind: "cluster_settings".to_owned(),
                    id: id.to_owned(),
                    value: "{}".to_owned(),
                })
                .expect("put")
                .next_state;
        }
        let deltas = takeover_deltas(&state).expect("deltas");
        assert_eq!(deltas.len(), 1);
        assert!(matches!(
            &deltas[0],
            ClusterStateDelta::PutCustom { id, .. } if id == "persistent"
        ));
    }

    #[test]
    fn metadata_stays_untaken_until_the_marker_is_written() {
        let dir = std::env::temp_dir().join(format!("quorix-takeover-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        assert!(!has_untaken_metadata(&dir));
        std::fs::write(local_metadata_path(&dir), b"x").expect("file");
        assert!(has_untaken_metadata(&dir));
        write_atomic(&dir.join(ADOPTED_MARKER), b"1").expect("marker");
        assert!(!has_untaken_metadata(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn test_node(
        name: &str,
        raft_id: u64,
        roles: &[&str],
        placement_version: u32,
    ) -> quorix_common::ClusterNode {
        quorix_common::ClusterNode {
            id: quorix_common::NodeId::new(name).expect("id"),
            raft_id,
            name: name.to_owned(),
            control_addr: format!("{name}:9301"),
            data_addr: format!("{name}:9300"),
            http_addr: format!("{name}:9200"),
            roles: roles.iter().map(|role| (*role).to_owned()).collect(),
            version: "1".to_owned(),
            attributes: Default::default(),
            present: true,
            placement_version,
            process_id: String::new(),
        }
    }

    fn create_index_delta(name: &str, uuid: IndexUuid, replicas: u32) -> ClusterStateDelta {
        ClusterStateDelta::CreateIndex {
            uuid,
            name: name.to_owned(),
            settings: IndexSettings::new(1, replicas),
            mapping: Default::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        }
    }

    #[test]
    fn ensure_takeover_safe_checks_primary_placement_against_current_state() {
        let me = quorix_common::NodeId::new("a").expect("id");
        let uuid = IndexUuid::from_bytes([1; 16]);
        let books_uuid = IndexUuid::from_bytes([2; 16]);
        let logs_uuid = IndexUuid::from_bytes([3; 16]);
        let apply = |state: &ClusterState, delta| {
            state
                .apply_delta_pure(delta)
                .expect("delta applies")
                .next_state
        };

        let empty = ClusterState::empty(uuid, "c");
        assert!(
            ensure_takeover_safe(&empty, &me, &[create_index_delta("books", books_uuid, 0)])
                .is_err(),
            "refuse while founder is not present"
        );

        let manager_only = apply(
            &empty,
            ClusterStateDelta::NodeJoined {
                node: test_node("a", 1, &["cluster_manager"], 1),
            },
        );
        ensure_takeover_safe(&manager_only, &me, &[]).expect("nothing to place");
        let err = ensure_takeover_safe(
            &manager_only,
            &me,
            &[create_index_delta("books", books_uuid, 0)],
        )
        .expect_err("the documents are on a node without the data role");
        assert!(err.to_string().contains("no data role"), "{err}");

        let a_node = test_node("a", 1, &["cluster_manager", "data"], 1);
        let b_data = test_node("b", 2, &["cluster_manager", "data"], 1);
        let b_manager = test_node("b", 2, &["cluster_manager"], 1);

        let only_a_data = apply(
            &apply(
                &empty,
                ClusterStateDelta::NodeJoined {
                    node: a_node.clone(),
                },
            ),
            ClusterStateDelta::NodeJoined { node: b_manager },
        );
        ensure_takeover_safe(
            &only_a_data,
            &me,
            &[
                create_index_delta("books", books_uuid, 0),
                create_index_delta("logs", logs_uuid, 0),
            ],
        )
        .expect("non-data peer cannot receive a primary");

        let b_first = apply(
            &apply(
                &empty,
                ClusterStateDelta::NodeJoined {
                    node: b_data.clone(),
                },
            ),
            ClusterStateDelta::NodeJoined {
                node: a_node.clone(),
            },
        );
        let err =
            ensure_takeover_safe(&b_first, &me, &[create_index_delta("books", books_uuid, 0)])
                .expect_err("other data node first in order would take primary");
        assert!(err.to_string().contains("books"), "{err}");
        assert!(err.to_string().contains("[b]"), "{err}");

        let a_first = apply(
            &apply(&empty, ClusterStateDelta::NodeJoined { node: a_node }),
            ClusterStateDelta::NodeJoined {
                node: b_data.clone(),
            },
        );
        ensure_takeover_safe(
            &a_first,
            &me,
            &[
                create_index_delta("books", books_uuid, 0),
                create_index_delta("logs", logs_uuid, 0),
            ],
        )
        .expect("legacy placement keeps zero-replica indices on first data node");
        let err = ensure_takeover_safe(
            &a_first,
            &me,
            &[
                create_index_delta("books", books_uuid, 1),
                create_index_delta("logs", logs_uuid, 1),
            ],
        )
        .expect_err("legacy placement balances second replicated index onto b");
        assert!(err.to_string().contains("logs"), "{err}");
        assert!(err.to_string().contains("[b]"), "{err}");

        let already_created = apply(&a_first, create_index_delta("books", books_uuid, 0));
        ensure_takeover_safe(
            &already_created,
            &me,
            &[create_index_delta("books", books_uuid, 0)],
        )
        .expect("repeating an already created index stays harmless");

        let spread = apply(
            &a_first,
            ClusterStateDelta::SetPlacementVersion {
                version: 1,
                nodes: [me.clone(), b_data.id.clone()].into_iter().collect(),
            },
        );
        let err = ensure_takeover_safe(
            &spread,
            &me,
            &[
                create_index_delta("books", books_uuid, 0),
                create_index_delta("logs", logs_uuid, 0),
            ],
        )
        .expect_err("spread placement balances second zero-replica index onto b");
        assert!(err.to_string().contains("logs"), "{err}");
        assert!(err.to_string().contains("[b]"), "{err}");

        let exclude_a = ClusterStateDelta::PutCustom {
            kind: "cluster_settings".to_owned(),
            id: "persistent".to_owned(),
            value: r#"{"cluster.routing.allocation.exclude._name":"a"}"#.to_owned(),
        };
        let err = ensure_takeover_safe(
            &spread,
            &me,
            &[exclude_a, create_index_delta("books", books_uuid, 0)],
        )
        .expect_err("persistent exclude rule pushes primary onto b");
        assert!(err.to_string().contains("[b]"), "{err}");
    }

    #[test]
    fn check_metadata_accepts_plain_indices_and_data_streams() {
        let dir =
            std::env::temp_dir().join(format!("quorix-takeover-check-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        let uuid = IndexUuid::from_bytes([9; 16]);
        let path = local_metadata_path(&dir);
        {
            let store = LocalWalMetadataStore::open(&path, uuid, "c").expect("open");
            store
                .apply_delta_sync(create_index_delta(
                    "books",
                    IndexUuid::from_bytes([10; 16]),
                    0,
                ))
                .expect("create index");
        }
        check_metadata(&dir, uuid, "c").expect("plain indices are allowed");
        {
            let store = LocalWalMetadataStore::open(&path, uuid, "c").expect("reopen");
            store
                .apply_delta_sync(ClusterStateDelta::CreateDataStream {
                    data_stream: quorix_common::DataStreamMetadata {
                        name: "logs-ds".to_owned(),
                        timestamp_field: "@timestamp".to_owned(),
                        generation: 1,
                        backing_indices: vec![".ds-logs-ds-000001".to_owned()],
                        template: "logs-tpl".to_owned(),
                        hidden: false,
                        allow_custom_routing: false,
                        created_at_ms: 0,
                    },
                    backing_uuid: IndexUuid::from_bytes([11; 16]),
                    settings: IndexSettings::new(1, 0),
                    mapping: Default::default(),
                    shards: Vec::new(),
                    primary_terms: Vec::new(),
                })
                .expect("create data stream");
        }
        check_metadata(&dir, uuid, "c").expect("data streams are accepted");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn takeover_preserves_split_indices_and_checks_version_and_all_units() {
        let me = quorix_common::NodeId::new("a").expect("id");
        let uuid = IndexUuid::from_bytes([21; 16]);
        let split_uuid = IndexUuid::from_bytes([22; 16]);
        let solo = ClusterState::empty(uuid, "c")
            .apply_delta_pure(ClusterStateDelta::CreateSplitIndex {
                uuid: split_uuid,
                name: "split-books".to_owned(),
                settings: IndexSettings::new(2, 0),
                mapping: Default::default(),
                primary_terms: Vec::new(),
            })
            .expect("create split standalone")
            .next_state;
        let deltas = takeover_deltas(&solo).expect("deltas");
        assert_eq!(deltas.len(), 1);
        assert!(
            matches!(&deltas[0], ClusterStateDelta::CreateSplitIndex { name, .. } if name == "split-books")
        );

        let a_v2 = test_node("a", 1, &["cluster_manager", "data"], 2);
        let b_v2 = test_node("b", 2, &["cluster_manager", "data"], 2);
        let apply = |state: &ClusterState, delta| {
            state
                .apply_delta_pure(delta)
                .expect("delta applies")
                .next_state
        };
        let v0 = apply(
            &ClusterState::empty(uuid, "c"),
            ClusterStateDelta::NodeJoined { node: a_v2.clone() },
        );
        let err = ensure_takeover_safe(&v0, &me, &deltas)
            .expect_err("split takeover must wait for placement version 2");
        assert!(err.to_string().contains("placement version"), "{err}");

        let two = apply(
            &apply(&v0, ClusterStateDelta::NodeJoined { node: b_v2.clone() }),
            ClusterStateDelta::SetPlacementVersion {
                version: 1,
                nodes: [me.clone(), b_v2.id.clone()].into_iter().collect(),
            },
        );
        let two = apply(
            &apply(&two, ClusterStateDelta::NodeJoined { node: a_v2 }),
            ClusterStateDelta::NodeJoined { node: b_v2.clone() },
        );
        let two_v2 = apply(
            &two,
            ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::SHARD_PLACEMENT_VERSION,
                nodes: [me.clone(), b_v2.id.clone()].into_iter().collect(),
            },
        );
        let err = ensure_takeover_safe(&two_v2, &me, &deltas)
            .expect_err("shard 1 placed on b must refuse takeover");
        assert!(err.to_string().contains("shard [1]"), "{err}");
        assert!(err.to_string().contains("[b]"), "{err}");
    }

    #[test]
    fn takeover_preserves_commit_primary_terms_above_one() {
        let me = quorix_common::NodeId::new("a").expect("id");
        let uuid = IndexUuid::from_bytes([31; 16]);
        let idx_uuid = IndexUuid::from_bytes([32; 16]);
        let solo = ClusterState::empty(uuid, "c")
            .apply_delta_pure(create_index_delta("restored", idx_uuid, 0))
            .expect("create")
            .next_state;
        let mut commit_terms = BTreeMap::new();
        commit_terms.insert(idx_uuid, vec![3]);
        let deltas = takeover_deltas_with_terms(&solo, &commit_terms).expect("deltas");
        assert!(matches!(
            &deltas[0],
            ClusterStateDelta::CreateIndex { primary_terms, .. } if primary_terms == &[3]
        ));

        let v2 = ClusterState::empty(uuid, "c")
            .apply_delta_pure(ClusterStateDelta::NodeJoined {
                node: test_node("a", 1, &["cluster_manager", "data"], 2),
            })
            .expect("join")
            .next_state
            .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
                version: 1,
                nodes: vec![me.clone()],
            })
            .expect("v1")
            .next_state
            .apply_delta_pure(ClusterStateDelta::NodeJoined {
                node: test_node("a", 1, &["cluster_manager", "data"], 2),
            })
            .expect("rejoin v2")
            .next_state
            .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::SHARD_PLACEMENT_VERSION,
                nodes: vec![me.clone()],
            })
            .expect("v2")
            .next_state;
        let err = ensure_takeover_safe(&v2, &me, &deltas)
            .expect_err("term > 1 takeover must wait for placement version 3");
        assert!(err.to_string().contains("[3]"), "{err}");

        let v3 = v2
            .apply_delta_pure(ClusterStateDelta::NodeJoined {
                node: test_node(
                    "a",
                    1,
                    &["cluster_manager", "data"],
                    quorix_common::PRIMARY_TERM_PLACEMENT_VERSION,
                ),
            })
            .expect("rejoin v3")
            .next_state
            .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::PRIMARY_TERM_PLACEMENT_VERSION,
                nodes: vec![me.clone()],
            })
            .expect("v3")
            .next_state;
        ensure_takeover_safe(&v3, &me, &deltas).expect("v3 allows term > 1 takeover");
    }

    fn cluster_with_version(
        uuid: IndexUuid,
        nodes: &[(&str, u64, u32)],
        version: u32,
    ) -> ClusterState {
        let apply = |state: &ClusterState, delta| {
            state
                .apply_delta_pure(delta)
                .expect("delta applies")
                .next_state
        };
        let mut state = ClusterState::empty(uuid, "c");
        for &(name, raft_id, pv) in nodes {
            state = apply(
                &state,
                ClusterStateDelta::NodeJoined {
                    node: test_node(name, raft_id, &["cluster_manager", "data"], pv),
                },
            );
        }
        if version >= 1 {
            let ids: Vec<_> = nodes
                .iter()
                .map(|(name, _, _)| quorix_common::NodeId::new(*name).expect("id"))
                .collect();
            state = apply(
                &state,
                ClusterStateDelta::SetPlacementVersion {
                    version: 1,
                    nodes: ids.clone(),
                },
            );
            for &(name, raft_id, pv) in nodes {
                state = apply(
                    &state,
                    ClusterStateDelta::NodeJoined {
                        node: test_node(name, raft_id, &["cluster_manager", "data"], pv),
                    },
                );
            }
            if version >= 2 {
                state = apply(
                    &state,
                    ClusterStateDelta::SetPlacementVersion {
                        version,
                        nodes: ids,
                    },
                );
            }
        }
        state
    }

    fn ds_meta(name: &str, first: &str, generation: u64) -> quorix_common::DataStreamMetadata {
        quorix_common::DataStreamMetadata {
            name: name.to_owned(),
            timestamp_field: "event_time".to_owned(),
            generation,
            backing_indices: vec![first.to_owned()],
            template: "logs-tpl".to_owned(),
            hidden: true,
            allow_custom_routing: true,
            created_at_ms: 1_234,
        }
    }

    #[test]
    fn takeover_preserves_data_streams_order_layouts_terms_aliases_and_ism_order() {
        let uuid = IndexUuid::from_bytes([41; 16]);
        let b1 = IndexUuid::from_bytes([42; 16]);
        let b2 = IndexUuid::from_bytes([43; 16]);
        let b3 = IndexUuid::from_bytes([44; 16]);
        let apply = |state: &ClusterState, delta| {
            state
                .apply_delta_pure(delta)
                .expect("delta applies")
                .next_state
        };

        let mut solo = ClusterState::empty(uuid, "c");
        solo = apply(
            &solo,
            ClusterStateDelta::PutCustom {
                kind: "cluster_settings".to_owned(),
                id: "persistent".to_owned(),
                value: "{}".to_owned(),
            },
        );
        solo = apply(
            &solo,
            ClusterStateDelta::PutCustom {
                kind: PLUGIN_STATE_KIND.to_owned(),
                id: "ism".to_owned(),
                value: r#"{"policies":[],"managed":[]}"#.to_owned(),
            },
        );
        solo = apply(
            &solo,
            ClusterStateDelta::CreateDataStream {
                data_stream: ds_meta("logs", ".ds-logs-000001", 1),
                backing_uuid: b1,
                settings: IndexSettings::new(1, 0),
                mapping: Default::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        solo = apply(
            &solo,
            ClusterStateDelta::RolloverSplitDataStream {
                name: "logs".to_owned(),
                expected_generation: 1,
                new_backing_index: ".ds-logs-000002".to_owned(),
                new_backing_uuid: b2,
                settings: IndexSettings::new(2, 0),
                mapping: Default::default(),
                primary_terms: Vec::new(),
            },
        );
        solo = apply(
            &solo,
            ClusterStateDelta::RolloverDataStream {
                name: "logs".to_owned(),
                expected_generation: 2,
                new_backing_index: ".ds-logs-000003".to_owned(),
                new_backing_uuid: b3,
                settings: IndexSettings::new(1, 0),
                mapping: Default::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        // Simulate a deleted earliest backing index; generation stays 3 while [b2, b3] remain.
        solo = apply(&solo, ClusterStateDelta::DeleteIndex { index_uuid: b1 });
        solo = apply(
            &solo,
            ClusterStateDelta::UpdateAliases {
                actions: vec![AliasAction::Add {
                    index: ".ds-logs-000002".to_owned(),
                    alias: "logs-read".to_owned(),
                    definition: Default::default(),
                }],
            },
        );

        let mut commit_terms = BTreeMap::new();
        commit_terms.insert(b2, vec![2, 5]);
        commit_terms.insert(b3, vec![4]);
        let deltas = takeover_deltas_with_terms(&solo, &commit_terms).expect("deltas");
        assert_eq!(deltas.len(), 5);
        assert!(matches!(
            &deltas[0],
            ClusterStateDelta::PutCustom { kind, id, .. }
                if kind == "cluster_settings" && id == "persistent"
        ));
        assert!(matches!(
            &deltas[1],
            ClusterStateDelta::CreateSplitDataStream {
                data_stream,
                backing_uuid,
                primary_terms,
                ..
            } if data_stream.name == "logs"
                && data_stream.timestamp_field == "event_time"
                && data_stream.generation == 2
                && data_stream.backing_indices == vec![".ds-logs-000002"]
                && data_stream.template == "logs-tpl"
                && data_stream.hidden
                && data_stream.allow_custom_routing
                && data_stream.created_at_ms == 1_234
                && *backing_uuid == b2
                && primary_terms == &[2, 5]
        ));
        assert!(matches!(
            &deltas[2],
            ClusterStateDelta::RolloverDataStream {
                name,
                expected_generation,
                new_backing_index,
                new_backing_uuid,
                primary_terms,
                ..
            } if name == "logs"
                && *expected_generation == 2
                && new_backing_index == ".ds-logs-000003"
                && *new_backing_uuid == b3
                && primary_terms == &[4]
        ));
        assert!(matches!(
            &deltas[3],
            ClusterStateDelta::UpdateAliases { .. }
        ));
        assert!(matches!(
            &deltas[4],
            ClusterStateDelta::PutCustom { kind, id, .. }
                if kind == PLUGIN_STATE_KIND && id == "ism"
        ));

        let me = quorix_common::NodeId::new("a").expect("id");
        let v2 = cluster_with_version(uuid, &[("a", 1, 2)], 2);
        let err = ensure_takeover_safe(&v2, &me, &deltas)
            .expect_err("data stream primary terms require placement version 3");
        assert!(err.to_string().contains("[3]"), "{err}");

        let v3 = cluster_with_version(uuid, &[("a", 1, 3)], 3);
        ensure_takeover_safe(&v3, &me, &deltas).expect("v3 allows takeover");
        let mut rebuilt = v3;
        for delta in &deltas {
            rebuilt = apply(&rebuilt, delta.clone());
        }
        let ds = rebuilt.data_stream("logs").expect("rebuilt stream");
        assert_eq!(ds.generation, 3);
        assert_eq!(ds.timestamp_field, "event_time");
        assert_eq!(ds.template, "logs-tpl");
        assert_eq!(
            ds.backing_indices,
            vec![".ds-logs-000002", ".ds-logs-000003"]
        );
        assert!(ds.hidden);
        assert!(ds.allow_custom_routing);
        assert_eq!(ds.created_at_ms, 1_234);
        assert_eq!(rebuilt.indices[&b2].allocation.primary_term, 3);
        assert_eq!(rebuilt.indices[&b2].shard_allocations[0].primary_term, 6);
        assert_eq!(rebuilt.indices[&b3].allocation.primary_term, 5);
        assert!(
            rebuilt
                .alias("logs-read")
                .is_some_and(|b| b.contains_key(".ds-logs-000002"))
        );
        assert!(rebuilt.custom_value(PLUGIN_STATE_KIND, "ism").is_some());
    }

    #[test]
    fn takeover_data_stream_replay_is_idempotent_and_refuses_collisions() {
        let uuid = IndexUuid::from_bytes([51; 16]);
        let b1 = IndexUuid::from_bytes([52; 16]);
        let b2 = IndexUuid::from_bytes([53; 16]);
        let b3 = IndexUuid::from_bytes([54; 16]);
        let other = IndexUuid::from_bytes([55; 16]);
        let me = quorix_common::NodeId::new("a").expect("id");
        let apply = |state: &ClusterState, delta| {
            state
                .apply_delta_pure(delta)
                .expect("delta applies")
                .next_state
        };

        let mut solo = ClusterState::empty(uuid, "c");
        solo = apply(
            &solo,
            ClusterStateDelta::CreateDataStream {
                data_stream: ds_meta("logs", ".ds-logs-000001", 1),
                backing_uuid: b1,
                settings: IndexSettings::new(1, 0),
                mapping: Default::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        solo = apply(
            &solo,
            ClusterStateDelta::RolloverDataStream {
                name: "logs".to_owned(),
                expected_generation: 1,
                new_backing_index: ".ds-logs-000002".to_owned(),
                new_backing_uuid: b2,
                settings: IndexSettings::new(1, 0),
                mapping: Default::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        solo = apply(
            &solo,
            ClusterStateDelta::RolloverDataStream {
                name: "logs".to_owned(),
                expected_generation: 2,
                new_backing_index: ".ds-logs-000003".to_owned(),
                new_backing_uuid: b3,
                settings: IndexSettings::new(1, 0),
                mapping: Default::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        let deltas = takeover_deltas(&solo).expect("deltas");
        assert_eq!(deltas.len(), 3);

        // Repeat after stopping after gen 1, gen 2, and all 3 gens (even at placement version 2).
        for stop_after in 1..=3 {
            let mut partial = cluster_with_version(uuid, &[("a", 1, 2)], 2);
            for delta in &deltas[..stop_after] {
                partial = apply(&partial, delta.clone());
            }
            ensure_takeover_safe(&partial, &me, &deltas).expect("partial retry is safe");
            for delta in &deltas {
                if is_data_stream_delta(delta) && data_stream_delta_already_applied(&partial, delta)
                {
                    continue;
                }
                partial = apply(&partial, delta.clone());
            }
            let ds = partial.data_stream("logs").expect("stream");
            assert_eq!(ds.generation, 3);
            assert_eq!(
                ds.backing_indices,
                vec![".ds-logs-000001", ".ds-logs-000002", ".ds-logs-000003"]
            );
            assert_eq!(partial.indices.len(), 3);
        }

        // Different existing stream with same name must be refused (never roll over into it).
        let base = cluster_with_version(uuid, &[("a", 1, 3)], 3);
        let colliding_stream = apply(
            &base,
            ClusterStateDelta::CreateDataStream {
                data_stream: ds_meta("logs", ".ds-logs-000001", 1),
                backing_uuid: other,
                settings: IndexSettings::new(1, 0),
                mapping: Default::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        assert!(matches!(
            ensure_takeover_safe(&colliding_stream, &me, &deltas),
            Err(QuorixError::ResourceAlreadyExists { .. })
        ));

        // Plain index with the same name must also be refused.
        let colliding_index = apply(&base, create_index_delta("logs", other, 0));
        assert!(matches!(
            ensure_takeover_safe(&colliding_index, &me, &deltas),
            Err(QuorixError::ResourceAlreadyExists { .. })
        ));

        // Two data nodes: refuse when placement pushes a backing index primary onto another node.
        let b_first = cluster_with_version(uuid, &[("b", 2, 3), ("a", 1, 3)], 3);
        let err = ensure_takeover_safe(&b_first, &me, &deltas)
            .expect_err("other data node would take backing index primary");
        assert!(err.to_string().contains("[b]"), "{err}");

        // Invalid standalone stream metadata (empty backing list, generation < live count) refuses.
        let mut empty_ds = solo.clone();
        let mut next = (*empty_ds.data_streams).clone();
        next.insert(
            "broken".to_owned(),
            std::sync::Arc::new(quorix_common::DataStreamMetadata {
                name: "broken".to_owned(),
                timestamp_field: "@timestamp".to_owned(),
                generation: 1,
                backing_indices: Vec::new(),
                template: "t".to_owned(),
                hidden: false,
                allow_custom_routing: false,
                created_at_ms: 0,
            }),
        );
        empty_ds.data_streams = std::sync::Arc::new(next);
        assert!(takeover_deltas(&empty_ds).is_err());

        let mut bad_gen = solo;
        let mut next = (*bad_gen.data_streams).clone();
        next.insert(
            "logs".to_owned(),
            std::sync::Arc::new(quorix_common::DataStreamMetadata {
                generation: 2,
                backing_indices: vec![
                    ".ds-logs-000001".to_owned(),
                    ".ds-logs-000002".to_owned(),
                    ".ds-logs-000003".to_owned(),
                ],
                ..ds_meta("logs", ".ds-logs-000001", 2)
            }),
        );
        bad_gen.data_streams = std::sync::Arc::new(next);
        assert!(takeover_deltas(&bad_gen).is_err());
    }
}
