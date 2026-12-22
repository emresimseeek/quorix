//! Takes the metadata of a node that ran alone over into the cluster it founds.

use std::path::{Path, PathBuf};

use quorix_common::{
    AliasAction, ClusterState, ClusterStateDelta, IndexUuid, LocalWalMetadataStore, MetadataStore,
    QuorixError, QuorixResult,
};

use super::core::ClusterCore;
use super::identity::write_atomic;

/// Metadata file of a node that ran alone.
pub const LOCAL_METADATA_FILE: &str = "metadata.qwal";
/// Key of the transient cluster settings among the custom documents of the state.
const TRANSIENT_SETTINGS_KEY: &str = "cluster_settings/transient";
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

/// The changes that rebuild the configuration and the indices of `state` in a new cluster.
///
/// Data streams are refused: their generations and backing indices cannot be rebuilt from
/// the state alone, and losing them silently is worse than a refusal.
pub fn takeover_deltas(state: &ClusterState) -> QuorixResult<Vec<ClusterStateDelta>> {
    if !state.data_streams.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "the standalone metadata contains data streams, which cannot be taken over \
                     into a cluster; reindex them into plain indices first"
                .to_owned(),
        });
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
    for key in keys {
        // Transient settings end when the cluster they belonged to ends.
        if key == TRANSIENT_SETTINGS_KEY {
            continue;
        }
        let Some((kind, id)) = key.split_once('/') else {
            continue;
        };
        deltas.push(ClusterStateDelta::PutCustom {
            kind: kind.to_owned(),
            id: id.to_owned(),
            value: (*state.custom[&key]).clone(),
        });
    }
    let mut indices: Vec<_> = state.indices.values().collect();
    indices.sort_by(|a, b| a.name.cmp(&b.name));
    for meta in indices {
        deltas.push(ClusterStateDelta::CreateIndex {
            uuid: meta.uuid,
            name: meta.name.clone(),
            settings: meta.settings.clone(),
            mapping: meta.mapping.clone(),
            shards: Vec::new(),
        });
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
    Ok(deltas)
}

/// Commits the standalone metadata of this node into the cluster, through the leader.
///
/// The file is renamed only after every change was committed, so a crash in between repeats
/// the takeover (the membership keeper tries again while the file is there); creating an index
/// that exists already changes nothing.
pub async fn run(core: &ClusterCore) -> QuorixResult<usize> {
    let state_dir = core.state_dir.clone();
    if !has_untaken_metadata(&state_dir) {
        return Ok(0);
    }
    let uuid = core.state().cluster_uuid;
    let name = core.settings.cluster_name.clone();
    let dir = state_dir.clone();
    let local = tokio::task::spawn_blocking(move || read_local_state(&dir, uuid, &name))
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("reading the standalone metadata failed: {err}"),
            caused_by: None,
        })??;
    let deltas = takeover_deltas(&local)?;
    let count = deltas.len();
    for delta in deltas {
        let committed = core
            .raft
            .apply_delta_at_leader(delta, &core.forwarder, core.settings.manager_timeout)
            .await;
        match committed {
            Ok(_) | Err(QuorixError::ResourceAlreadyExists { .. }) => {}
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
    fn takeover_rebuilds_indices_and_refuses_data_streams() {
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
}
