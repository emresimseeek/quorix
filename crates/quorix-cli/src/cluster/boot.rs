//! Opens the cluster side of a node that is not alone.

use std::path::Path;
use std::sync::Arc;

use quorix_common::{IndexUuid, NodeId, QuorixError, QuorixResult};
use quorix_http::EngineMetadataStore;
use quorix_raft::has_durable_raft_state;
use quorix_storage::NativeStorageIo;
use quorix_transport::QuicTlsConfig;

use super::core::{ClusterCore, CoreInput};
use super::discovery::founder_name;
use super::server::NodeHandler;
use super::settings::ClusterSettings;
use super::store::ClusterStore;
use super::takeover;
use crate::config::NodeConfig;
use crate::logging::NodeLogger;

/// What a clustered node needs from its cluster side to build its engine.
pub struct Clustered {
    /// The core with transport and Raft.
    pub core: Arc<ClusterCore>,
    /// The metadata store of the engine.
    pub store: Arc<EngineMetadataStore>,
}

/// Checks the start, binds the transport, and opens Raft on files under `state_dir`.
pub async fn open(
    config: &NodeConfig,
    node_id: NodeId,
    state_dir: &Path,
    storage: Arc<NativeStorageIo>,
    cluster_uuid: IndexUuid,
    loaded_transport_tls: Option<QuicTlsConfig>,
    logger: &NodeLogger,
) -> QuorixResult<Clustered> {
    let settings = ClusterSettings::from_config(config)?;
    if config.security_enabled && config.transport_tls.is_none() {
        return Err(QuorixError::IllegalArgument {
            reason: "a cluster with security enabled needs transport TLS (transport.tls.*): nodes \
                     would otherwise accept any peer"
                .to_owned(),
        });
    }
    if let Some(tls) = &config.transport_tls
        && !tls.client_auth
        && tls.nodes_dn.is_empty()
    {
        // Every call of a node needs a verified peer certificate; without client authentication
        // the cluster would refuse all of them.
        return Err(QuorixError::IllegalArgument {
            reason: "a cluster with transport TLS needs transport.tls.client_auth: nodes verify \
                     the certificates of their peers"
                .to_owned(),
        });
    }
    let raft_dir = state_dir.join("raft");
    // The directory does not exist before the first start.
    let has_raft = raft_dir.try_exists()?
        && has_durable_raft_state(storage.as_ref(), &raft_dir)
            .await
            .map_err(|err| QuorixError::Io {
                reason: format!("failed to inspect {}: {err}", raft_dir.display()),
                caused_by: None,
            })?;
    let founder =
        founder_name(&settings.initial_cluster_manager_nodes) == Some(settings.node_name.as_str());
    if !has_raft && takeover::has_untaken_metadata(state_dir) {
        if !founder {
            return Err(QuorixError::IllegalArgument {
                reason: takeover::refusal_text(state_dir),
            });
        }
        // Reject unadoptable standalone metadata before creating Raft state so the node never
        // founds an empty cluster.
        let dir = state_dir.to_path_buf();
        let cluster_name = settings.cluster_name.clone();
        tokio::task::spawn_blocking(move || {
            takeover::check_metadata(&dir, cluster_uuid, &cluster_name)
        })
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("reading the standalone metadata failed: {err}"),
            caused_by: None,
        })??;
    }
    let tls: QuicTlsConfig = match (loaded_transport_tls, &config.transport_tls) {
        (Some(tls), _) => tls,
        (None, Some(tls)) => tls.quic_tls_config()?,
        (None, None) => {
            logger.warn(
                "cluster",
                "transport_without_peer_authentication",
                &[("reason", "no transport TLS files are set; traffic between nodes is encrypted but peers are not authenticated")],
            );
            QuicTlsConfig::self_signed_accept_any_peer(settings.node_name.clone())?
        }
    };
    let handler = NodeHandler::new();
    let opened = ClusterCore::open(
        CoreInput {
            settings,
            node_id,
            state_dir: state_dir.to_path_buf(),
            path_data: config.path_data.clone(),
            storage,
            cluster_uuid,
            tls,
            logger: logger.clone(),
            roles: config.node_roles.clone(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
        },
        handler,
    )
    .await?;
    let core = opened.core;
    let store = EngineMetadataStore::from_sync(Arc::new(ClusterStore::new(Arc::clone(&core))));
    logger.info(
        "cluster",
        "cluster_side_opened",
        &[
            ("restarted", if opened.restarted { "true" } else { "false" }),
            ("control", &core.transport.control_addr().to_string()),
        ],
    );
    Ok(Clustered { core, store })
}
