//! Quorix node runtime, startup recovery orchestration, and graceful shutdown drain.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use quorix_common::{
    CircuitBreakerRegistry, ClusterNode, ClusterStateDelta, IndexUuid, LocalWalMetadataStore,
    MemoryBudget, NodeId, OsRng, QuorixError, QuorixResult, ShardKey, ThreadPoolRegistry,
    detect_memory_limit_bytes,
};
use quorix_http::cluster_service::{ClusterService, StandaloneCluster};
use quorix_http::{
    EngineMetadataStore, HttpHandler, HttpSecurityMode, HttpServerConfig, NodeHandshakeInfo,
    NodePersistence, OtlpTracer, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
use quorix_storage::{AlignedBufPool, NativeStorageIo, ReactorConfig};

use crate::cluster::boot;
use crate::cluster::discovery::same_description;
use crate::cluster::engine_port::{
    EnginePort, RealEngine, restore_local_index, without_other_copies,
};
use crate::cluster::forward::ForwardingHandler;
use crate::cluster::identity::{DataDirLock, load_or_create_node_id, write_atomic};
use crate::cluster::loopback::LocalHttp;
use crate::cluster::repl_rpc::Replication;
use crate::cluster::runtime::ClusterRuntime;
use crate::cluster::service::CoreClusterService;
use crate::cluster::state_loop::StateListener;
use crate::config::{NodeConfig, format_bytes, metadata_state_dir};
use crate::logging::NodeLogger;
use crate::storage_backend::{DEFAULT_WAL_SEGMENT_BYTES, DiskNodePersistence};

/// Time without bulk writes, refreshes or merges after which idle workers are asked to return
/// their allocator pages.
const MEMORY_TRIM_IDLE_AFTER: Duration = Duration::from_secs(2);
/// Time given to idle workers to collect before the final program-wide purge runs.
const MEMORY_TRIM_SETTLE: Duration = Duration::from_millis(500);

/// Running Quorix server instance.
pub struct QuorixNode {
    config: NodeConfig,
    logger: NodeLogger,
    engine: Option<Arc<SingleNodeEngine>>,
    persistence: Option<Arc<DiskNodePersistence>>,
    refresh_cancel: Option<tokio::sync::watch::Sender<bool>>,
    refresh_task: Option<tokio::task::JoinHandle<()>>,
    /// Disk watermarks of a node without a cluster; in a cluster the leader checks them.
    disk_watermarks: Option<Arc<crate::disk_watermarks::Standalone>>,
    disk_watermark_task: Option<tokio::task::JoinHandle<()>>,
    ready_flag: Arc<quorix_http::ReadinessFlag>,
    readiness_task: Option<tokio::task::JoinHandle<()>>,
    tls_watch_task: Option<tokio::task::JoinHandle<()>>,
    job_runner: Option<quorix_http::job_runner::JobRunner>,
    resize_reconciler: Option<quorix_http::indices_ops::ResizeReconciler>,
    server_handle: ServerHandle,
    internal_server: Option<ServerHandle>,
    cluster: Option<ClusterRuntime>,
    local_addr: SocketAddr,
    /// Held until the node is gone: no second process may use the data directories.
    _data_lock: DataDirLock,
}

impl QuorixNode {
    /// Boots the node: detects memory budget, opens metadata & native storage reactor, recovers
    /// indices + `.qseg` segments + trailing WAL records, and binds the HTTP server.
    pub async fn start(config: NodeConfig) -> QuorixResult<Self> {
        let logger = NodeLogger::new(&config.node_name);
        quorix_common::outbound_tls::install_settings(config.outbound.clone());

        // Role-aware validation: every node must declare at least one valid role and
        // `cluster_manager`-only tiebreakers must not declare data/ingest/ml roles.
        if config.node_roles.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "node.roles must not be empty (e.g. [cluster_manager, data, ingest] or [cluster_manager])"
                    .to_owned(),
            });
        }
        if config.is_tiebreaker()
            && config
                .node_roles
                .iter()
                .any(|r| matches!(r.as_str(), "data" | "ingest" | "ml" | "search"))
        {
            return Err(QuorixError::IllegalArgument {
                reason: "cluster_manager-only tiebreaker node must declare only [cluster_manager]"
                    .to_owned(),
            });
        }

        // Emit structured warnings for ignored JVM-only OpenSearch settings.
        for warning in &config.warnings {
            logger.warn(
                "quorix-cli",
                "ignored_legacy_setting",
                &[("key", &warning.key), ("reason", &warning.reason)],
            );
        }

        // Load transport TLS PEM files once (bounded) so the transport resolver and the file
        // watcher share the exact same baseline bytes with no gap between startup and polling.
        let loaded_transport_tls = match config.transport_tls.as_ref() {
            Some(tls_cfg) => {
                let (cert, key, ca) = tls_cfg.read_pem_files()?;
                let quic_tls = tls_cfg.quic_tls_config_from_pem(&cert, &key, &ca)?;
                let hot = quic_tls.hot_certs();
                logger.info(
                    "quorix-cli",
                    "transport_tls_loaded",
                    &[
                        ("subject", &hot.current_subject()),
                        ("generation", &hot.generation().to_string()),
                    ],
                );
                Some((cert, key, ca, quic_tls))
            }
            None => None,
        };
        let mut transport_watch_baseline = loaded_transport_tls
            .as_ref()
            .map(|(cert, key, ca, _)| (cert.clone(), key.clone(), ca.clone()));
        let mut preloaded_quic_tls = loaded_transport_tls.map(|(_, _, _, quic_tls)| quic_tls);

        // Compute deterministic JVM-less memory budget.
        let total_mem = config
            .memory_limit_bytes
            .unwrap_or_else(detect_memory_limit_bytes);
        let budget = MemoryBudget::from_total_bytes(total_mem, config.memory_profile);
        let breakers = CircuitBreakerRegistry::from_budget(&budget);

        logger.info(
            "quorix-cli",
            "memory_budget_initialized",
            &[
                ("profile", budget.profile.as_str()),
                ("total", &format_bytes(budget.total_bytes)),
                ("os_page_cache", &format_bytes(budget.os_page_cache_bytes)),
                ("knn", &format_bytes(budget.knn_bytes)),
                (
                    "indexing_buffer",
                    &format_bytes(budget.indexing_buffer_bytes),
                ),
                (
                    "query_inflight",
                    &format_bytes(budget.query_in_flight_bytes),
                ),
            ],
        );

        // Build isolated CPU thread pools.
        let cores = std::thread::available_parallelism()
            .map(NonZeroUsize::get)
            .unwrap_or(2);
        let pool_cfg = config.build_thread_pool_config(cores);
        let pools = Arc::new(ThreadPoolRegistry::new(pool_cfg)?);

        // Ensure all path.data directories exist, lock them, and open the metadata store.
        for dir in &config.path_data {
            std::fs::create_dir_all(dir)?;
        }
        let data_lock = DataDirLock::acquire(&config.path_data)?;
        let state_dir = metadata_state_dir(&config.path_data);
        std::fs::create_dir_all(&state_dir)?;
        let node_id = load_or_create_node_id(&state_dir)?;
        let cluster_uuid_path = state_dir.join("cluster_uuid");
        let cluster_uuid = load_or_create_cluster_uuid(&cluster_uuid_path)?;
        let io = Arc::new(NativeStorageIo::new_with_blocking_workers(
            ReactorConfig::default(),
            ReactorConfig::default_blocking_worker_count(),
        )?);
        let standalone_process_id = IndexUuid::generate(&mut OsRng::new()).to_hyphenated_string();
        let (engine_store, cluster_core) = if config.is_clustered() {
            let parts = boot::open(
                &config,
                node_id.clone(),
                &state_dir,
                Arc::clone(&io),
                cluster_uuid,
                preloaded_quic_tls.take(),
                &logger,
            )
            .await?;
            (parts.store, Some(parts.core))
        } else {
            let meta_wal_path = state_dir.join("metadata.qwal");
            let store = Arc::new(LocalWalMetadataStore::open(
                &meta_wal_path,
                cluster_uuid,
                &config.cluster_name,
            )?);
            let meta_stats = store.recovery_stats();
            logger.info(
                "quorix-cli",
                "metadata_wal_opened",
                &[
                    ("path", &meta_wal_path.display().to_string()),
                    ("replayed", &meta_stats.replayed_records.to_string()),
                    (
                        "truncated_bytes",
                        &meta_stats.truncated_tail_bytes.to_string(),
                    ),
                ],
            );
            let engine_store = EngineMetadataStore::from_local(store);
            SingleNodeEngine::forget_transient_settings(&engine_store)?;
            register_alone(
                &engine_store,
                &config,
                &node_id,
                None,
                &standalone_process_id,
            )?;
            (engine_store, None)
        };

        // Initialize native storage reactor & 4KB-aligned buffer pool.
        let buf_pool = AlignedBufPool::new();
        let persistence = Arc::new(DiskNodePersistence::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            tokio::runtime::Handle::current(),
            config.path_data.clone(),
            quorix_common::durability::wal_segment_bytes(DEFAULT_WAL_SEGMENT_BYTES),
        ));
        persistence.set_keep_untracked_wal(config.is_clustered());
        {
            let store_for_split = Arc::clone(&engine_store);
            persistence.set_split_lookup(Arc::new(move |uuid| {
                store_for_split
                    .current_state()
                    .index_by_uuid(&uuid)
                    .filter(|meta| meta.is_split())
                    .map(|meta| meta.settings.number_of_shards)
            }));
        }
        logger.info(
            "quorix-cli",
            "storage_initialized",
            &[
                ("backend", io.backend_kind().as_str()),
                ("disks", &config.path_data.len().to_string()),
            ],
        );

        // Construct engine with durability hooks.
        let indexing_buf = usize::try_from(budget.write_buffer_bytes(config.index_buffer_size))
            .unwrap_or(quorix_http::DEFAULT_INDEXING_BUFFER_BYTES);
        let persistence_dyn: Arc<dyn NodePersistence> =
            Arc::clone(&persistence) as Arc<dyn NodePersistence>;
        let engine = quorix_http::engine_with_engine_store_and_persistence(
            Arc::clone(&engine_store),
            Arc::clone(&pools),
            indexing_buf,
            Some(persistence_dyn),
        )?;
        engine.try_set_breakers(breakers.clone())?;
        let cluster_service: Arc<dyn ClusterService> = match &cluster_core {
            Some(core) => Arc::new(CoreClusterService::new(Arc::clone(core))),
            None => Arc::new(StandaloneCluster::new(node_id.clone())),
        };
        engine.set_cluster(cluster_service);
        if let Some(core) = &cluster_core {
            engine.set_resize_identity(core.node_id.clone(), core.describe().process_id);
        } else {
            engine.set_resize_identity(node_id.clone(), standalone_process_id.clone());
        }
        if let Some(core) = &cluster_core {
            crate::cluster::service::register_repo_verify(core, Arc::clone(&engine));
            crate::cluster::service::register_shard_history(core, Arc::clone(&engine));
            crate::cluster::service::register_open_report(core, Arc::clone(&engine));
        }
        engine
            .snapshot_engine()
            .set_allowed_repo_paths(config.path_repo.clone());
        engine
            .snapshot_engine()
            .set_allowed_urls(config.repo_allowed_urls.clone());
        quorix_http::set_reindex_remote_allowlist(config.reindex_remote_allowlist.clone());
        engine.set_remote_cluster_allowlist(config.remote_cluster_allowlist.clone());
        engine.set_remote_cluster_credentials(config.remote_cluster_credentials.clone());
        // Wire remote ML connector runtime, envelope-encryption KMS, and NeuralInferenceProvider.
        let ml_roles = crate::ml_kms::ml_node_roles_from_config(&config.node_roles);
        engine.set_ml_node_roles(ml_roles);
        engine.set_ml_runtime_handle(tokio::runtime::Handle::current());
        match crate::ml_kms::load_ml_kms(
            config.ml_keystore_path.as_deref(),
            &state_dir,
            config.is_clustered(),
        ) {
            Ok(Some(loaded)) => {
                if let Some(path) = loaded
                    .missing_file
                    .filter(|_| engine.ml_state().has_encrypted_connectors())
                {
                    let msg = format!(
                        "ML keystore [{}] is missing while encrypted connector credentials exist; restore the original keystore or recreate connector credentials",
                        path.display()
                    );
                    logger.error("quorix-cli", "ml_keystore_missing", &[("error", &msg)]);
                    engine.ml_runtime().set_kms_error(msg);
                } else {
                    engine.set_ml_kms(loaded.kms);
                }
            }
            Ok(None) => {}
            Err(err) => {
                let msg = err.to_string();
                logger.error("quorix-cli", "ml_keystore_load_failed", &[("error", &msg)]);
                engine.ml_runtime().set_kms_error(msg);
            }
        }
        engine.apply_ml_node_defaults(quorix_http::ml_runtime::MlNodeDefaults {
            trusted_connector_endpoints_regex: config.ml_trusted_connector_endpoints_regex.clone(),
            trusted_connector_private_endpoints_regex: config
                .ml_trusted_connector_private_endpoints_regex
                .clone(),
            private_ip_enabled: config.ml_connector_private_ip_enabled,
            restricted_ip_patterns: config.ml_connector_restricted_ip_patterns.clone(),
            max_json_size: config.ml_max_json_size,
        })?;
        engine.set_neural_provider(Arc::new(
            quorix_http::ml_runtime::MlHttpNeuralProvider::new(
                Arc::clone(engine.ml_state()),
                Arc::clone(engine.ml_runtime()),
            ),
        ));
        if let Some(ref value) = config.auto_create_index {
            engine.set_node_auto_create_index(value.clone())?;
        }
        let watermarks = &config.disk_watermarks;
        engine.set_node_disk_watermarks(
            &watermarks.low,
            &watermarks.high,
            &watermarks.flood_stage,
        )?;
        for remote in config.remote_clusters.values() {
            engine.register_static_remote_cluster(remote.clone())?;
        }
        engine.restore_snapshot_repositories()?;

        // Finish or undo interrupted splits in every index directory (including directories not
        // listed in cluster state) before opening anything inside them.
        let split_recovered = crate::split_files::recover_split_dirs(&config.path_data)?;
        if split_recovered > 0 {
            logger.info(
                "quorix-cli",
                "split_recovery_complete",
                &[("directories", &split_recovered.to_string())],
            );
        }

        // Recover all persisted indices, flushed .qseg bundles, and trailing WAL records.
        let cluster_state = engine_store.current_state();
        let mut recovered_indices = 0usize;
        let mut recovered_segments = 0usize;
        let mut replayed_wal_records = 0usize;
        let cluster_indices: Vec<(ShardKey, String)> = cluster_state
            .indices
            .iter()
            .flat_map(|(uuid, meta)| {
                let name = meta.name.clone();
                meta.unit_allocations()
                    .filter(|(_, alloc)| holds_copy(alloc, &node_id))
                    .map(move |(unit, _)| (ShardKey::new(*uuid, unit), name.clone()))
            })
            .collect();
        let clustered = cluster_core.is_some();
        // Compare each index's on-disk layout with the cluster state before opening any unit.
        // A mismatch keeps the files intact and skips only that index so the node still starts.
        let mut skip_uuids = std::collections::HashSet::new();
        for (uuid, meta) in cluster_state.indices.iter() {
            let index_dir = persistence.index_dir_for(&meta.name, *uuid);
            let layout = match crate::split_files::inspect_index_layout(&index_dir) {
                Ok(layout) => layout,
                Err(err) => {
                    logger.error(
                        "quorix-cli",
                        "index_layout_mismatch",
                        &[
                            ("index", &meta.name),
                            ("uuid", &uuid.to_hyphenated_string()),
                            ("error", &err.to_string()),
                        ],
                    );
                    skip_uuids.insert(*uuid);
                    continue;
                }
            };
            match crate::split_files::reconcile_disk_layout(layout, meta, &node_id) {
                crate::split_files::LayoutAction::Absent
                | crate::split_files::LayoutAction::Open => {}
                crate::split_files::LayoutAction::ConvertLocal => {
                    if let Err(err) = flush_and_split_whole_copy(
                        &engine,
                        &persistence,
                        meta,
                        &node_id,
                        &index_dir,
                    ) {
                        logger.error(
                            "quorix-cli",
                            "index_layout_mismatch",
                            &[
                                ("index", &meta.name),
                                ("uuid", &uuid.to_hyphenated_string()),
                                ("error", &err.to_string()),
                            ],
                        );
                        skip_uuids.insert(*uuid);
                    }
                }
                crate::split_files::LayoutAction::DiscardAndRecover if clustered => {
                    if let Err(err) = crate::split_files::discard_whole_dir(&index_dir) {
                        logger.error(
                            "quorix-cli",
                            "index_layout_mismatch",
                            &[
                                ("index", &meta.name),
                                ("uuid", &uuid.to_hyphenated_string()),
                                ("error", &err.to_string()),
                            ],
                        );
                    }
                    skip_uuids.insert(*uuid);
                }
                crate::split_files::LayoutAction::DiscardAndRecover
                | crate::split_files::LayoutAction::RefuseMissingSplitMarker => {
                    logger.error(
                        "quorix-cli",
                        "index_layout_mismatch",
                        &[
                            ("index", &meta.name),
                            ("uuid", &uuid.to_hyphenated_string()),
                            (
                                "error",
                                "index is split in cluster state but shard 0 has no SPLIT_UNIT marker; files kept intact and index left unassigned",
                            ),
                        ],
                    );
                    skip_uuids.insert(*uuid);
                }
                crate::split_files::LayoutAction::RefuseSplitOnWhole => {
                    logger.error(
                        "quorix-cli",
                        "index_layout_mismatch",
                        &[
                            ("index", &meta.name),
                            ("uuid", &uuid.to_hyphenated_string()),
                            (
                                "error",
                                "index has split files on disk while cluster state is whole; files kept intact and index left unassigned",
                            ),
                        ],
                    );
                    skip_uuids.insert(*uuid);
                }
                crate::split_files::LayoutAction::RefuseCountMismatch {
                    disk_shards,
                    state_shards,
                } => {
                    let msg = format!(
                        "index has [{disk_shards}] shards on disk but cluster state expects [{state_shards}]; files kept intact and index left unassigned"
                    );
                    logger.error(
                        "quorix-cli",
                        "index_layout_mismatch",
                        &[
                            ("index", &meta.name),
                            ("uuid", &uuid.to_hyphenated_string()),
                            ("error", &msg),
                        ],
                    );
                    skip_uuids.insert(*uuid);
                }
            }
        }
        for (key, index_name) in cluster_indices {
            if skip_uuids.contains(&key.uuid) {
                if !clustered {
                    let reason =
                        "its files do not fit the index; see index_layout_mismatch in the log";
                    engine.fail_shard(&index_name, key, reason.to_owned());
                }
                continue;
            }
            // In a cluster, a shard whose copies are on other nodes has no files here. A node
            // that runs alone opens every shard of its state, also one whose directory is lost.
            if clustered && !persistence.has_local_copy(&index_name, key)? {
                continue;
            }
            let complete_holes = cluster_state
                .index_by_uuid(&key.uuid)
                .and_then(|meta| meta.unit_allocation(key.shard))
                .is_none_or(|alloc| without_other_copies(alloc, &node_id));
            // A node that runs alone has no other copy to take a lost shard from.
            let there = if clustered {
                Ok(())
            } else {
                persistence.check_shard_there(&index_name, key)
            };
            let (segments, records) = match there.and_then(|()| {
                restore_local_index(&engine, &persistence, &index_name, key, complete_holes)
            }) {
                Ok(recovered) => recovered,
                // A node that runs alone goes on without the shard: ending here would take
                // every other index with it, and the requests that could repair or delete it.
                Err(err) if !clustered => {
                    logger.error(
                        "quorix-cli",
                        "shard_recovery_failed",
                        &[
                            ("index", &index_name),
                            ("shard", &key.shard.to_string()),
                            ("error", &err.to_string()),
                        ],
                    );
                    engine.fail_shard(&index_name, key, err.to_string());
                    continue;
                }
                Err(err) => return Err(err),
            };
            // Standalone has no promoter; keep the reopened shard term at least at state term.
            if !clustered
                && let Some(state_term) = cluster_state
                    .index_by_uuid(&key.uuid)
                    .and_then(|meta| meta.unit_allocation(key.shard))
                    .map(|alloc| alloc.primary_term)
                && state_term > 1
            {
                engine.set_primary_term_of(key, state_term)?;
            }
            recovered_segments += segments;
            replayed_wal_records += records;
            recovered_indices += 1;
        }
        if !clustered {
            engine.spawn_closed_shard_retry();
        }
        logger.info(
            "quorix-cli",
            "recovery_complete",
            &[
                ("indices", &recovered_indices.to_string()),
                ("segments", &recovered_segments.to_string()),
                ("wal_records", &replayed_wal_records.to_string()),
            ],
        );

        if config.security_enabled {
            engine
                .security_config_store()
                .set_auth_cache_ttl_minutes(config.security_cache_ttl_minutes);
            if cluster_core.is_some() {
                // The user is created once the cluster has a cluster manager, after the start;
                // a weak password is refused here, as for a node that runs alone.
                if let Some(password) = initial_admin_password_from_env() {
                    quorix_security::validate_initial_admin_password(&password)
                        .map_err(|err| err.to_quorix_error())?;
                }
            } else {
                bootstrap_initial_admin(&engine, &logger)?;
            }
            match &config.masking_salt {
                Some(salt) => quorix_search::set_masking_salt(salt)?,
                None => logger.warn(
                    "quorix-cli",
                    "default_compliance_salt",
                    &[(
                        "reason",
                        "masked fields use the default salt; set plugins.security.compliance.salt to 16 random characters, the same on all nodes",
                    )],
                ),
            }
        }

        // Bind HTTP server.
        let bind_addr = parse_bind_addr(&config.network_host, config.http_port)?;
        check_security_bind_policy(&logger, &config, bind_addr)?;
        let handshake = NodeHandshakeInfo::default()
            .with_cluster_name(&config.cluster_name)
            .with_node_name(&config.node_name)
            .with_cluster_uuid(cluster_uuid.to_hyphenated_string());

        let security_mode = if config.security_enabled {
            HttpSecurityMode::Enforced
        } else {
            HttpSecurityMode::Disabled
        };
        let http_cfg = HttpServerConfig::default()
            .with_bind_addr(bind_addr)
            .with_max_content_length(config.http_max_content_length)
            .with_security_mode(security_mode)
            .with_handshake(handshake.clone());

        let unified_handler = Arc::new(UnifiedHttpHandler::new(
            Arc::clone(&engine),
            handshake.clone(),
        ));
        unified_handler.bind_jobs();
        let unified: Arc<dyn HttpHandler> = unified_handler;
        let handler: Arc<dyn HttpHandler> = match &cluster_core {
            Some(core) => ForwardingHandler::new(unified, Arc::clone(core), Arc::clone(&engine)),
            None => unified,
        };
        let ready_flag = Arc::new(quorix_http::ReadinessFlag::new(!config.is_clustered()));
        let http_metrics = Arc::new(quorix_http::metrics_handler::HttpMetrics::new());
        let server = QuorixHttpServer::bind(http_cfg, breakers.clone())
            .await?
            .with_metrics(Arc::clone(&http_metrics))
            .with_observability_engine(Arc::clone(&engine))?
            .with_readiness_flag(Arc::clone(&ready_flag))
            .with_security_mode(security_mode)
            .with_security_store(Arc::clone(engine.security_config_store()));
        let (server_after_tls, http_loaded) = apply_http_tls(server, &config, &logger)?;
        let mut server = server_after_tls;
        let mut ssl_state = quorix_http::tls_handler::SecuritySslState::new();
        let mut tls_watch_targets = Vec::new();
        if let (Some(loaded), Some(tls)) = (http_loaded, &config.http_tls) {
            let resolver = loaded.resolver;
            ssl_state = ssl_state.with_http_resolver(Arc::clone(&resolver));
            let expiry_resolver = Arc::clone(&resolver);
            http_metrics.register_cert_expiry(
                "http",
                Arc::new(move || expiry_resolver.not_after_unix_secs()),
            );
            let reload_resolver = Arc::clone(&resolver);
            let active_resolver = Arc::clone(&resolver);
            tls_watch_targets.push(crate::tls_watch::WatchedCertFiles {
                listener: "http",
                cert_path: tls.cert_file.clone(),
                key_path: tls.key_file.clone(),
                ca_path: tls.ca_file.clone(),
                initial_cert: loaded.cert_pem,
                initial_key: loaded.key_pem,
                initial_ca: loaded.ca_pem,
                active_state: Arc::new(move || {
                    (
                        active_resolver.current_fingerprint(),
                        active_resolver.generation(),
                    )
                }),
                reload: Arc::new(move |cert_pem, key_pem| {
                    reload_resolver.reload_from_pem(cert_pem, key_pem)
                }),
            });
        }
        if let (Some(core), Some(tls), Some((initial_cert, initial_key, initial_ca))) = (
            &cluster_core,
            &config.transport_tls,
            transport_watch_baseline.take(),
        ) && let Some(hot_certs) = core.transport.hot_certs()
        {
            let hot_for_api_reload = Arc::clone(hot_certs);
            let cert_file = tls.cert_file.clone();
            let key_file = tls.key_file.clone();
            let transport_reload_api: quorix_http::tls_handler::TransportReloadCallback =
                Arc::new(move || {
                    hot_for_api_reload
                        .reload_from_files(&cert_file, &key_file)
                        .map(|r| quorix_security::ReloadCertsReport {
                            reload_type: "transport".to_owned(),
                            reloaded_at_ms: r.reloaded_at_ms,
                            cert_subject: r.cert_subject,
                            cert_sha256_fingerprint: r.cert_sha256_fingerprint,
                            generation: r.generation,
                        })
                });
            let hot_for_watch_reload = Arc::clone(hot_certs);
            let transport_reload_bytes: crate::tls_watch::ReloadFn =
                Arc::new(move |cert_pem, key_pem| {
                    hot_for_watch_reload
                        .reload_from_pem(cert_pem, key_pem)
                        .map(|r| quorix_security::ReloadCertsReport {
                            reload_type: "transport".to_owned(),
                            reloaded_at_ms: r.reloaded_at_ms,
                            cert_subject: r.cert_subject,
                            cert_sha256_fingerprint: r.cert_sha256_fingerprint,
                            generation: r.generation,
                        })
                });
            let hot_for_info = Arc::clone(hot_certs);
            let transport_info: quorix_http::tls_handler::TransportCertInfoCallback =
                Arc::new(move || {
                    let r = hot_for_info.current_report();
                    quorix_security::ReloadCertsReport {
                        reload_type: "transport".to_owned(),
                        reloaded_at_ms: r.reloaded_at_ms,
                        cert_subject: r.cert_subject,
                        cert_sha256_fingerprint: r.cert_sha256_fingerprint,
                        generation: r.generation,
                    }
                });
            ssl_state =
                ssl_state.with_transport_callbacks(transport_reload_api, Some(transport_info));
            let hot_for_expiry = Arc::clone(hot_certs);
            http_metrics.register_cert_expiry(
                "transport",
                Arc::new(move || hot_for_expiry.not_after_unix_secs()),
            );
            let hot_for_active = Arc::clone(hot_certs);
            tls_watch_targets.push(crate::tls_watch::WatchedCertFiles {
                listener: "transport",
                cert_path: tls.cert_file.clone(),
                key_path: tls.key_file.clone(),
                ca_path: tls.ca_file.clone(),
                initial_cert,
                initial_key,
                initial_ca: Some(initial_ca),
                active_state: Arc::new(move || {
                    (
                        hot_for_active.current_fingerprint(),
                        hot_for_active.generation(),
                    )
                }),
                reload: transport_reload_bytes,
            });
        }
        server = server.with_ssl_state(Arc::new(ssl_state));
        let tls_watch_task = crate::tls_watch::spawn(tls_watch_targets, logger.clone());
        if let Some(ref endpoint) = config.otlp_endpoint {
            let tracer = Arc::new(OtlpTracer::start(endpoint, &config.node_name)?);
            server = server.with_otlp_tracer(tracer);
            logger.info(
                "quorix-cli",
                "otlp_exporter_enabled",
                &[("endpoint", endpoint)],
            );
        }
        let local_addr = server.local_addr();
        let server_handle = server.start(Arc::clone(&handler));

        logger.info(
            "quorix-cli",
            "http_listening",
            &[
                ("addr", &local_addr.to_string()),
                ("cluster", &config.cluster_name),
                (
                    "max_content_length",
                    &format_bytes(config.http_max_content_length),
                ),
            ],
        );

        // A clustered node runs requests of other nodes through a listener of its own that only
        // this process can reach; they carry the credentials of the original request.
        let mut internal_server = None;
        let mut cluster = None;
        let mut readiness_task = None;
        if let Some(core) = &cluster_core {
            let internal_cfg = HttpServerConfig::default()
                .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
                .with_max_content_length(config.http_max_content_length)
                .with_security_mode(security_mode)
                .with_handshake(handshake.clone());
            let secret = {
                let mut rng = OsRng::new();
                format!(
                    "{}{}",
                    IndexUuid::generate(&mut rng).to_hyphenated_string(),
                    IndexUuid::generate(&mut rng).to_hyphenated_string()
                )
            };
            let internal = QuorixHttpServer::bind(internal_cfg, breakers)
                .await?
                .with_node_identity_secret(&secret)
                .with_observability_engine(Arc::clone(&engine))?
                .with_security_mode(security_mode)
                .with_security_store(Arc::clone(engine.security_config_store()));
            let _ = core
                .local_http
                .set(LocalHttp::new(internal.local_addr(), secret));
            internal_server = Some(internal.start(Arc::clone(&handler)));
            core.set_http_addr(local_addr);
            let port: Arc<dyn EnginePort> = Arc::new(RealEngine::with_failed_indices(
                Arc::clone(&engine),
                Arc::clone(&persistence),
                skip_uuids.clone(),
            ));
            let replication = Arc::new(Replication::build(
                Arc::clone(core),
                Arc::clone(&engine),
                Arc::clone(&port),
                tokio::runtime::Handle::current(),
            ));
            replication.register_calls();
            let conversion = crate::cluster::convert_shards::ConversionCoordinator::new(
                Arc::clone(core),
                Arc::clone(&engine),
                Arc::clone(&persistence),
                Arc::clone(&replication.trackers),
                tokio::runtime::Handle::current(),
            );
            conversion.register();
            let mut runtime = ClusterRuntime::start_with(
                Arc::clone(core),
                port,
                vec![
                    Arc::clone(&replication) as Arc<dyn StateListener>,
                    Arc::clone(&conversion) as Arc<dyn StateListener>,
                ],
            );
            runtime.adopt(replication.start(runtime.stop_signal())?);
            cluster = Some(runtime);
            readiness_task = Some(crate::cluster::readiness::spawn(
                Arc::clone(core),
                Arc::clone(&engine),
                Arc::clone(&ready_flag),
                config.readiness_catch_up_timeout,
                logger.clone(),
            ));
            if config.security_enabled {
                crate::cluster::admin_bootstrap::spawn(
                    Arc::clone(&engine),
                    Arc::clone(core),
                    logger.clone(),
                );
            }
        } else {
            register_alone(
                &engine_store,
                &config,
                &node_id,
                Some(local_addr),
                &standalone_process_id,
            )?;
        }

        // Start periodic background refresh scheduler (250ms tick).
        let (refresh_cancel, mut refresh_rx) = tokio::sync::watch::channel(false);
        let refresh_engine = Arc::clone(&engine);
        let refresh_logger = logger.clone();
        let refresh_task = tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(250));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            // Skip immediate first tick at t=0.
            interval.tick().await;
            let mut trim = quorix_common::memory_trim::TrimScheduler::new(
                MEMORY_TRIM_IDLE_AFTER,
                MEMORY_TRIM_SETTLE,
                std::time::Instant::now(),
            );
            let trim_enabled = quorix_common::memory_trim::collector_installed();
            loop {
                tokio::select! {
                    biased;
                    changed = refresh_rx.changed() => {
                        if changed.is_err() || *refresh_rx.borrow() {
                            break;
                        }
                    }
                    _ = interval.tick() => {
                        let eng = Arc::clone(&refresh_engine);
                        let res = tokio::task::spawn_blocking(move || {
                            let _ = eng.flush_due_async_wal();
                            let refreshed = eng.refresh_due_indices();
                            (refreshed, eng.write_activity())
                        })
                        .await;
                        let res = res.map(|(refreshed, activity)| {
                            if trim_enabled {
                                match trim.observe(
                                    std::time::Instant::now(),
                                    activity.ops,
                                    activity.busy,
                                ) {
                                    quorix_common::memory_trim::TrimAction::None => {}
                                    quorix_common::memory_trim::TrimAction::WakeWorkers => {
                                        quorix_common::memory_trim::request_collect();
                                        refresh_engine.pools().wake_for_trim();
                                    }
                                    quorix_common::memory_trim::TrimAction::FinalPurge => {
                                        drop(tokio::task::spawn_blocking(
                                            quorix_common::memory_trim::collect_now,
                                        ));
                                    }
                                }
                            }
                            refreshed
                        });
                        match res {
                            Ok(Ok(_)) => {}
                            Ok(Err(err)) => {
                                refresh_logger.warn(
                                    "quorix-cli",
                                    "periodic_refresh_error",
                                    &[("error", &err.to_string())],
                                );
                            }
                            Err(err) => {
                                refresh_logger.warn(
                                    "quorix-cli",
                                    "periodic_refresh_join_error",
                                    &[("error", &err.to_string())],
                                );
                            }
                        }
                    }
                }
            }
        });

        let disk_watermarks = cluster_core.is_none().then(|| {
            crate::disk_watermarks::Standalone::new(
                Arc::clone(&engine),
                Arc::clone(&engine_store),
                node_id.clone(),
                config.path_data.clone(),
                config.disk_watermarks.clone(),
                logger.clone(),
            )
        });
        let disk_watermark_task = disk_watermarks
            .as_ref()
            .map(|monitor| monitor.spawn(refresh_cancel.subscribe()));

        let job_runner = quorix_http::job_runner::spawn_job_runner(Arc::clone(&engine));
        let resize_reconciler = match &cluster_core {
            Some(core) => {
                let c_lead = Arc::clone(core);
                let c_term = Arc::clone(core);
                quorix_http::indices_ops::spawn_resize_reconciler(
                    Arc::clone(&engine),
                    move || c_lead.is_leader(),
                    move || {
                        let c = Arc::clone(&c_term);
                        async move { c.raft.wait_for_own_term(Duration::from_secs(5)).await }
                    },
                )
            }
            None => quorix_http::indices_ops::spawn_resize_reconciler(
                Arc::clone(&engine),
                || true,
                || async { true },
            ),
        };

        Ok(Self {
            config,
            logger,
            engine: Some(engine),
            persistence: Some(persistence),
            refresh_cancel: Some(refresh_cancel),
            refresh_task: Some(refresh_task),
            disk_watermarks,
            disk_watermark_task,
            ready_flag,
            readiness_task,
            tls_watch_task,
            job_runner: Some(job_runner),
            resize_reconciler: Some(resize_reconciler),
            server_handle,
            internal_server,
            cluster,
            local_addr,
            _data_lock: data_lock,
        })
    }

    /// Replaces how a node without a cluster reads its volumes (used by tests).
    pub fn set_disk_probe(&self, hook: crate::cluster::core::DiskProbeHook) {
        if let Some(monitor) = &self.disk_watermarks {
            monitor.set_probe(hook);
        }
    }

    /// Runs the disk check of a node without a cluster now (used by tests).
    pub async fn check_disk_watermarks_now(&self) {
        if let Some(monitor) = &self.disk_watermarks {
            monitor.check().await;
        }
    }

    /// Returns the actual bound HTTP socket address.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns a reference to the loaded [`NodeConfig`].
    #[must_use]
    pub const fn config(&self) -> &NodeConfig {
        &self.config
    }

    /// The cluster side of a node that is not alone.
    #[must_use]
    pub fn cluster_core(&self) -> Option<&Arc<crate::cluster::core::ClusterCore>> {
        self.cluster.as_ref().map(ClusterRuntime::core)
    }

    /// Returns the engine of this node.
    #[must_use]
    pub fn engine(&self) -> Option<&Arc<SingleNodeEngine>> {
        self.engine.as_ref()
    }

    /// Waits until the node can no longer do its work and says why. A node without a cluster
    /// has no such state: its stores report their errors to the requests and go on.
    pub async fn failed(&self) -> String {
        match &self.cluster {
            Some(cluster) => cluster.failed().await,
            None => std::future::pending().await,
        }
    }

    /// Stops taking requests after [`Self::failed`], for a process that is about to end. Nothing
    /// is flushed or told to the cluster: the disk or the task that failed could hold that up
    /// for good, and what was confirmed is in the WAL already.
    pub async fn halt(self, reason: &str, drain_timeout: Duration) {
        self.ready_flag.stop();
        self.logger
            .error("quorix-cli", "node_failed", &[("reason", reason)]);
        let deadline = tokio::time::Instant::now() + drain_timeout;
        self.server_handle.shutdown_handle().shutdown();
        if let Some(internal) = &self.internal_server {
            internal.shutdown_handle().shutdown();
        }
        let _ = tokio::time::timeout_at(deadline, self.server_handle.shutdown_and_wait()).await;
    }

    /// Executes the graceful shutdown drain protocol:
    /// 1. Stops accepting new HTTP connections and drains in-flight requests up to `drain_timeout`.
    /// 2. Flushes all open DWPT buffers to immutable `.qseg` bundles + `commit_<gen>.qmeta` + `fsync(dir)`.
    /// 3. Cleanly shuts down all per-shard WAL writer tasks.
    pub async fn shutdown_gracefully(self, drain_timeout: Duration) -> QuorixResult<()> {
        self.ready_flag.stop();
        if let Some(task) = self.readiness_task {
            task.abort();
            let _ = task.await;
        }
        if let Some(task) = self.tls_watch_task {
            task.abort();
            let _ = task.await;
        }
        if !self.config.shutdown_pre_drain_wait.is_zero() {
            self.logger.info(
                "quorix-cli",
                "shutdown_pre_drain_wait",
                &[(
                    "wait_ms",
                    &self.config.shutdown_pre_drain_wait.as_millis().to_string(),
                )],
            );
            tokio::time::sleep(self.config.shutdown_pre_drain_wait).await;
        }
        self.logger.info(
            "quorix-cli",
            "shutdown_drain_start",
            &[("timeout_ms", &drain_timeout.as_millis().to_string())],
        );

        let drain_deadline = tokio::time::Instant::now() + drain_timeout;
        self.server_handle.shutdown_handle().shutdown();
        match tokio::time::timeout_at(drain_deadline, self.server_handle.shutdown_and_wait()).await
        {
            Ok(Ok(())) => {
                self.logger
                    .info("quorix-cli", "http_drained", &[("status", "clean")]);
            }
            Ok(Err(err)) => {
                self.logger.warn(
                    "quorix-cli",
                    "http_drain_error",
                    &[("error", &err.to_string())],
                );
            }
            Err(_) => {
                self.logger.warn(
                    "quorix-cli",
                    "http_drain_timeout",
                    &[("timeout_ms", &drain_timeout.as_millis().to_string())],
                );
            }
        }

        if let Some(internal) = self.internal_server {
            internal.shutdown_handle().shutdown();
            match tokio::time::timeout_at(drain_deadline, internal.shutdown_and_wait()).await {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    self.logger.warn(
                        "quorix-cli",
                        "internal_http_drain_error",
                        &[("error", &err.to_string())],
                    );
                }
                Err(_) => {
                    self.logger.warn(
                        "quorix-cli",
                        "internal_http_drain_timeout",
                        &[("timeout_ms", &drain_timeout.as_millis().to_string())],
                    );
                }
            }
        }
        // Tell the cluster that this node goes before the data is flushed.
        if let Some(cluster) = self.cluster.as_ref() {
            cluster.leave().await;
        }

        // Stop periodic refresh scheduler before final drain/flush.
        if let Some(cancel) = self.refresh_cancel {
            let _ = cancel.send(true);
        }
        if let Some(task) = self.refresh_task {
            let _ = task.await;
        }
        if let Some(task) = self.disk_watermark_task {
            let _ = task.await;
        }

        // The job runner and resize reconciler write state: stop both before the flush.
        if let Some(reconciler) = self.resize_reconciler {
            reconciler.stop().await;
        }
        if let Some(runner) = self.job_runner {
            runner.stop().await;
        }

        // Flush all open DWPT buffers to durable .qseg + commit_<gen>.qmeta.
        if let Some(engine) = self.engine.as_ref() {
            // Best-effort AD checkpoint flush before merges stop / indices flush; awaited so the
            // blocking flush finishes before index flush starts (deadline checked between models).
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            let cluster = engine.cluster();
            if !cluster.is_clustered() || cluster.cluster_manager() == Some(cluster.local_node_id())
            {
                let ad_engine = Arc::clone(engine);
                let _ = tokio::task::spawn_blocking(move || {
                    quorix_http::detector_jobs::flush_checkpoints_for_shutdown(
                        &ad_engine, deadline,
                    );
                })
                .await;
            }
            // Running merges stop and discard their output: the flush below must not wait for them.
            engine.stop_merges();
            let engine = Arc::clone(engine);
            let flush_res = tokio::task::spawn_blocking(move || engine.flush_all())
                .await
                .map_err(|err| QuorixError::Internal {
                    reason: format!("flush_all join error: {err}"),
                    caused_by: None,
                })?;
            flush_res?;
            self.logger
                .info("quorix-cli", "indices_flushed", &[("status", "durable")]);
            // Capture plugin progress made by background work since the last REST mutation.
            // Only the cluster manager writes plugin state in a cluster; losing leadership right
            // before shutdown must not fail shutdown or overwrite the new leader.
            if let Some(engine) = self.engine.as_ref() {
                let cluster = engine.cluster();
                if !cluster.is_clustered()
                    || cluster.cluster_manager() == Some(cluster.local_node_id())
                {
                    let reg = Arc::clone(engine.plugin_registry());
                    let res = tokio::task::spawn_blocking(move || {
                        reg.persist_all_plugin_state_with_timeout(Duration::from_secs(5))
                    })
                    .await
                    .map_err(|err| QuorixError::Internal {
                        reason: format!("persist_all_plugin_state join error: {err}"),
                        caused_by: None,
                    })?;
                    match res {
                        Ok(()) | Err(QuorixError::NotLeader { .. }) => {}
                        Err(QuorixError::Timeout { reason }) => {
                            self.logger.warn(
                                "quorix-cli",
                                "plugin_state_shutdown_persist_skipped",
                                &[("reason", &reason)],
                            );
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
        }

        // Shut down all WAL writer tasks.
        if let Some(persistence) = self.persistence.as_ref() {
            persistence.shutdown_all_wals()?;
        }
        if let Some(cluster) = self.cluster {
            cluster.stop().await;
        }
        self.logger
            .info("quorix-cli", "shutdown_complete", &[("exit_code", "0")]);
        Ok(())
    }
}

/// Opens unit `0`, replays any WAL records above the last commit, flushes a commit covering
/// them, closes the unit and its WAL handle, and splits `<uuid>/0` in place.
fn flush_and_split_whole_copy(
    engine: &SingleNodeEngine,
    persistence: &DiskNodePersistence,
    meta: &quorix_common::IndexMetadata,
    node_id: &NodeId,
    index_dir: &std::path::Path,
) -> QuorixResult<()> {
    let whole = ShardKey::whole(meta.uuid);
    let complete_holes = without_other_copies(&meta.allocation, node_id);
    let _ = restore_local_index(engine, persistence, &meta.name, whole, complete_holes)?;
    let flush_res = (|| -> QuorixResult<()> {
        // `open_recovery_source_of` sets `commit_pending` and flushes even if the index is closed.
        let source = engine.open_recovery_source_of(whole)?;
        let local = source.local_checkpoint;
        let max = source.max_seq_no;
        drop(source);
        if local != max {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "source copy of [{}] has sequence gaps (local_checkpoint={local}, max_seq_no={max})",
                    meta.name
                ),
            });
        }
        Ok(())
    })();
    let _ = engine.detach_unit_zero(meta.uuid);
    persistence.close_shard_handle(whole)?;
    flush_res?;
    let opts = crate::split_files::SplitOptions {
        number_of_shards: meta.settings.number_of_shards,
        math: meta.shard_math(),
        source_closed: true,
        expected_uuid: Some(meta.uuid),
    };
    let _ = crate::split_files::split_shard_files(&index_dir.join("0"), opts)?;
    Ok(())
}

pub(crate) struct LoadedHttpTls {
    resolver: Arc<quorix_security::HotReloadCertResolver>,
    cert_pem: Vec<u8>,
    key_pem: Vec<u8>,
    ca_pem: Option<Vec<u8>>,
}

pub(crate) fn with_configured_http_tls(
    mut server: QuorixHttpServer,
    config: &NodeConfig,
) -> QuorixResult<(QuorixHttpServer, Option<LoadedHttpTls>)> {
    let Some(tls) = config.http_tls.as_ref() else {
        return Ok((server, None));
    };
    let cert_pem = crate::tls_watch::read_pem_bounded(&tls.cert_file)?;
    let key_pem = crate::tls_watch::read_pem_bounded(&tls.key_file)?;
    let resolver = Arc::new(quorix_security::HotReloadCertResolver::from_pem_with_paths(
        &cert_pem,
        &key_pem,
        &tls.cert_file,
        &tls.key_file,
    )?);
    let tls_cfg = quorix_security::HttpTlsConfig {
        enabled: true,
        pemcert_filepath: Some(tls.cert_file.clone()),
        pemkey_filepath: Some(tls.key_file.clone()),
        pemtrustedcas_filepath: tls.ca_file.clone(),
        clientauth_mode: if tls.client_auth {
            quorix_security::ClientAuthMode::Optional
        } else {
            quorix_security::ClientAuthMode::None
        },
        admin_dn: Vec::new(),
    };
    let trusted_ca = match &tls.ca_file {
        Some(path) => {
            Some(
                crate::tls_watch::read_pem_bounded(path).map_err(|err| QuorixError::Io {
                    reason: format!("failed to read HTTP TLS CA {}: {err}", path.display()),
                    caused_by: None,
                })?,
            )
        }
        None => None,
    };
    server = server.with_tls(&tls_cfg, Arc::clone(&resolver), trusted_ca.as_deref())?;
    Ok((
        server,
        Some(LoadedHttpTls {
            resolver,
            cert_pem,
            key_pem,
            ca_pem: trusted_ca,
        }),
    ))
}

fn apply_http_tls(
    server: QuorixHttpServer,
    config: &NodeConfig,
    logger: &NodeLogger,
) -> QuorixResult<(QuorixHttpServer, Option<LoadedHttpTls>)> {
    let (server, loaded) = with_configured_http_tls(server, config)?;
    if let Some(tls) = config.http_tls.as_ref() {
        logger.info(
            "quorix-cli",
            "http_tls_enabled",
            &[
                ("cert", &tls.cert_file.display().to_string()),
                ("key", &tls.key_file.display().to_string()),
            ],
        );
    }
    Ok((server, loaded))
}

fn parse_bind_addr(host: &str, port: u16) -> QuorixResult<SocketAddr> {
    let trimmed = host.trim();
    let invalid = |why: &str| QuorixError::IllegalArgument {
        reason: format!("invalid network host [{trimmed}]: {why}"),
    };
    match trimmed {
        "" | "_local_" => return Ok(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)),
        // Java parses "0" as the IPv4 wildcard address.
        "0" => return Ok(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), port)),
        "_site_" | "_global_" => {
            return Err(invalid(
                "_site_ and _global_ need interface enumeration, which is not supported; use an explicit IP address, 0.0.0.0 or a host name",
            ));
        }
        _ => {}
    }
    if trimmed.starts_with("_") && trimmed.ends_with("_") {
        return Err(invalid(
            "_[interface]_ values are not supported; use an explicit IP address, 0.0.0.0 or a host name",
        ));
    }
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        return Ok(SocketAddr::new(ip, port));
    }
    // Host name: resolve and prefer an IPv4 address.
    let resolved: Vec<SocketAddr> = std::net::ToSocketAddrs::to_socket_addrs(&(trimmed, port))
        .map_err(|err| invalid(&format!("cannot resolve host name ({err})")))?
        .collect();
    resolved
        .iter()
        .find(|a| a.is_ipv4())
        .or_else(|| resolved.first())
        .copied()
        .ok_or_else(|| invalid("host name resolved to no address"))
}

/// Logs a warning when the HTTP listener is reachable from the network while security is off.
/// Refuses unsafe security/bind combinations: a non-loopback listener without security needs the
/// explicit `quorix.insecure.allow_remote=true` opt-in, and enforced security needs HTTP TLS
/// unless `plugins.security.ssl.http.enabled=false` is set explicitly.
fn check_security_bind_policy(
    logger: &NodeLogger,
    config: &NodeConfig,
    bind_addr: SocketAddr,
) -> QuorixResult<()> {
    if !config.security_enabled && !bind_addr.ip().is_loopback() {
        if !config.allow_insecure_remote {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "refusing to listen on non-loopback address [{bind_addr}] while security is disabled; set plugins.security.disabled=false, bind to 127.0.0.1, or opt in with quorix.insecure.allow_remote=true"
                ),
            });
        }
        logger.warn(
            "quorix-cli",
            "http_exposed_without_security",
            &[
                ("bind", &bind_addr.to_string()),
                (
                    "reason",
                    "HTTP listens on a non-loopback address while security is disabled (quorix.insecure.allow_remote=true); anyone who can reach this address has full access",
                ),
            ],
        );
    }
    if config.security_enabled && config.http_tls.is_none() && !config.http_tls_opt_out {
        return Err(QuorixError::IllegalArgument {
            reason: "security is enforced but HTTP TLS is not configured; set http.tls.cert and http.tls.key, or opt out explicitly with plugins.security.ssl.http.enabled=false".to_owned(),
        });
    }
    Ok(())
}

/// `true` when `node` holds a copy of the index, or the index was never placed.
fn holds_copy(allocation: &quorix_common::IndexAllocation, node: &NodeId) -> bool {
    let unplaced = allocation.primary.is_none()
        && allocation.in_sync.is_empty()
        && allocation.recovering.is_empty();
    unplaced
        || allocation.primary.as_ref() == Some(node)
        || allocation.in_sync.contains(node)
        || allocation.recovering.contains(node)
}

/// The transport address that a node without a cluster shows in its reports. Nothing listens
/// there; clients and dashboards expect an address.
fn lone_transport_addr(publish_host: Option<&str>, http: Option<SocketAddr>, port: u16) -> String {
    match (publish_host, http.map(|addr| addr.ip())) {
        (Some(host), _) if host.contains(':') => format!("[{host}]:{port}"),
        (Some(host), _) => format!("{host}:{port}"),
        (None, Some(ip)) if !ip.is_unspecified() => SocketAddr::new(ip, port).to_string(),
        _ => format!("127.0.0.1:{port}"),
    }
}

/// Lists a node that runs alone in its own cluster state; unchanged data writes nothing.
fn register_alone(
    store: &EngineMetadataStore,
    config: &NodeConfig,
    node_id: &NodeId,
    http: Option<SocketAddr>,
    process_id: &str,
) -> QuorixResult<()> {
    let known = store.current_state().node(node_id).cloned();
    let http_addr = match http {
        Some(addr) => addr.to_string(),
        None => known
            .as_ref()
            .map(|n| n.http_addr.clone())
            .unwrap_or_default(),
    };
    let mut attributes = config.node_attributes.clone();
    attributes.insert(
        quorix_common::ML_ENCRYPTED_CREDENTIALS_ATTR.to_owned(),
        "true".to_owned(),
    );
    attributes.insert(quorix_common::COMPAT_108_ATTR.to_owned(), "true".to_owned());
    attributes.insert(quorix_common::COMPAT_110_ATTR.to_owned(), "true".to_owned());
    attributes.insert(
        quorix_common::COMPAT_SEMANTIC_OPTIONS_ATTR.to_owned(),
        "true".to_owned(),
    );
    let node = ClusterNode {
        id: node_id.clone(),
        raft_id: ClusterNode::raft_id_for(node_id),
        name: config.node_name.clone(),
        control_addr: String::new(),
        data_addr: lone_transport_addr(config.publish_host.as_deref(), http, config.transport_port),
        http_addr,
        roles: config.node_roles.clone(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        attributes,
        present: true,
        placement_version: 0,
        process_id: process_id.to_owned(),
    };
    if known.is_some_and(|k| k.present && same_description(&k, &node)) {
        return Ok(());
    }
    store.apply_delta_sync(ClusterStateDelta::NodeJoined { node })?;
    Ok(())
}

fn load_or_create_cluster_uuid(path: &std::path::Path) -> QuorixResult<IndexUuid> {
    match std::fs::read_to_string(path) {
        Ok(content) => {
            if let Some(bytes) = parse_hyphenated_uuid(content.trim()) {
                return Ok(IndexUuid::from_bytes(bytes));
            }
            // Match `load_or_create_node_id`: never silently replace a damaged identity file.
            Err(QuorixError::IllegalArgument {
                reason: format!(
                    "the cluster uuid file {} is damaged; restore it from a backup instead of \
                     regenerating a new cluster identity",
                    path.display()
                ),
            })
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let uuid = IndexUuid::generate(&mut OsRng::new());
            write_atomic(path, uuid.to_hyphenated_string().as_bytes())?;
            Ok(uuid)
        }
        Err(err) => Err(QuorixError::Io {
            reason: format!("failed to read the cluster uuid {}: {err}", path.display()),
            caused_by: None,
        }),
    }
}

fn parse_hyphenated_uuid(s: &str) -> Option<[u8; 16]> {
    let hex: String = s.chars().filter(|c| *c != '-').collect();
    if hex.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

/// Environment variable carrying the initial administrator password.
pub const INITIAL_ADMIN_PASSWORD_ENV: &str = "QUORIX_INITIAL_ADMIN_PASSWORD";
/// OpenSearch-compatible fallback for [`INITIAL_ADMIN_PASSWORD_ENV`].
pub const INITIAL_ADMIN_PASSWORD_ENV_FALLBACK: &str = "OPENSEARCH_INITIAL_ADMIN_PASSWORD";

/// Reads the initial administrator password from the environment (empty values count as unset).
fn initial_admin_password_from_env() -> Option<String> {
    [
        INITIAL_ADMIN_PASSWORD_ENV,
        INITIAL_ADMIN_PASSWORD_ENV_FALLBACK,
    ]
    .into_iter()
    .find_map(|name| std::env::var(name).ok().filter(|v| !v.is_empty()))
}

/// Creates the initial `admin` user when security is enabled and no internal user exists yet.
///
/// A weak password aborts startup; a missing password only logs one warning. Existing users are
/// never overwritten. The password is never logged.
pub(crate) fn bootstrap_initial_admin(
    engine: &SingleNodeEngine,
    logger: &NodeLogger,
) -> QuorixResult<()> {
    if !engine.has_no_internal_users() {
        return Ok(());
    }
    let Some(password) = initial_admin_password_from_env() else {
        logger.warn(
            "quorix-cli",
            "security_no_users",
            &[(
                "hint",
                "security is enabled but no internal user exists; every request will be rejected \
                 until one is created. Set QUORIX_INITIAL_ADMIN_PASSWORD (or \
                 OPENSEARCH_INITIAL_ADMIN_PASSWORD) and restart to create the 'admin' user",
            )],
        );
        return Ok(());
    };
    if engine.bootstrap_initial_admin(&password)? {
        logger.info(
            "quorix-cli",
            "initial_admin_created",
            &[("user", quorix_security::INITIAL_ADMIN_USER)],
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn path_repo_wires_into_snapshot_engine() {
        let base =
            std::env::temp_dir().join(format!("quorix-cli-path-repo-test-{}", std::process::id()));
        let data_dir = base.join("data");
        let allowed = base.join("repos");
        let child = allowed.join("backup");
        let outside = base.join("outside");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&data_dir).expect("create data dir");
        std::fs::create_dir_all(&allowed).expect("create allowed repo dir");
        std::fs::create_dir_all(&outside).expect("create outside dir");

        let config = NodeConfig {
            http_port: 0,
            transport_port: 0,
            transport_control_port: 0,
            path_data: vec![data_dir],
            path_repo: vec![base.join("unused"), allowed.clone()],
            disk_watermarks: crate::DiskWatermarks::disabled_for_tests(),
            ..NodeConfig::default()
        };
        let node = QuorixNode::start(config)
            .await
            .expect("start node with path.repo");
        let repos = node
            .engine()
            .expect("data node engine")
            .snapshot_engine()
            .repositories();

        let ok_body = format!(
            r#"{{"type":"fs","settings":{{"location":"{}"}}}}"#,
            child.display()
        );
        repos
            .create_from_json("ok", ok_body.as_bytes())
            .expect("fs repo under path.repo must be accepted");

        let out_body = format!(
            r#"{{"type":"fs","settings":{{"location":"{}"}}}}"#,
            outside.display()
        );
        let err = repos
            .create_from_json("out", out_body.as_bytes())
            .expect_err("fs repo outside path.repo must be rejected");
        assert!(
            err.to_string().contains(&format!(
                "[out] location [{}] doesn't match any of the locations specified by path.repo",
                outside.display()
            )),
            "unexpected error: {err}"
        );

        node.shutdown_gracefully(Duration::from_secs(30))
            .await
            .expect("shutdown node");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn missing_ml_keystore_does_not_abort_node_startup() {
        let base = std::env::temp_dir().join(format!(
            "quorix-cli-missing-ml-ks-test-{}",
            std::process::id()
        ));
        let data_dir = base.join("data");
        let missing_ks = base.join("does-not-exist.keystore");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&data_dir).expect("create data dir");

        let config = NodeConfig {
            http_port: 0,
            transport_port: 0,
            transport_control_port: 0,
            path_data: vec![data_dir],
            ml_keystore_path: Some(missing_ks),
            disk_watermarks: crate::DiskWatermarks::disabled_for_tests(),
            ..NodeConfig::default()
        };
        let node = QuorixNode::start(config)
            .await
            .expect("node must still start when ml keystore is missing");
        let engine = node.engine().expect("data node engine");
        assert!(engine.ml_runtime().kms().is_none());
        assert!(
            engine
                .ml_runtime()
                .kms_error()
                .is_some_and(|e| e.contains("keystore"))
        );

        node.shutdown_gracefully(Duration::from_secs(30))
            .await
            .expect("shutdown node");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn load_or_create_cluster_uuid_refuses_damaged_or_unreadable_file() {
        let base = std::env::temp_dir().join(format!(
            "quorix-cluster-uuid-test-{}-{}",
            std::process::id(),
            IndexUuid::generate(&mut OsRng::new()).to_hyphenated_string()
        ));
        std::fs::create_dir_all(&base).expect("temp dir");
        let path = base.join("cluster_uuid");

        let created = load_or_create_cluster_uuid(&path).expect("create");
        let reloaded = load_or_create_cluster_uuid(&path).expect("reload");
        assert_eq!(created, reloaded);

        std::fs::write(&path, "not-a-uuid\n").expect("damage");
        let err = load_or_create_cluster_uuid(&path).expect_err("damaged must fail");
        assert!(err.to_string().contains("damaged"), "{err}");
        assert_eq!(
            std::fs::read_to_string(&path).expect("read damaged"),
            "not-a-uuid\n",
            "damaged cluster_uuid must not be overwritten"
        );

        std::fs::remove_file(&path).expect("remove file");
        std::fs::create_dir(&path).expect("dir in place of file");
        assert!(
            load_or_create_cluster_uuid(&path).is_err(),
            "unreadable cluster_uuid must fail"
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}

#[cfg(test)]
mod bind_tests {
    use super::parse_bind_addr;

    #[test]
    fn special_and_literal_hosts() {
        let a = |h: &str| parse_bind_addr(h, 9200).map(|s| s.ip().to_string());
        assert_eq!(a("_local_").unwrap(), "127.0.0.1");
        assert_eq!(a("").unwrap(), "127.0.0.1");
        assert_eq!(a("0").unwrap(), "0.0.0.0");
        assert_eq!(a("0.0.0.0").unwrap(), "0.0.0.0");
        assert_eq!(a("::").unwrap(), "::");
        assert_eq!(a("10.1.2.3").unwrap(), "10.1.2.3");
        assert!(!a("localhost").unwrap().is_empty());
        assert!(a("_site_").is_err());
        assert!(a("_global_").is_err());
        assert!(a("_eth0_").is_err());
    }

    #[test]
    fn a_node_alone_shows_a_transport_address() {
        let shown =
            |publish, http: &str| super::lone_transport_addr(publish, http.parse().ok(), 9300);
        assert_eq!(shown(None, "0.0.0.0:9200"), "127.0.0.1:9300");
        assert_eq!(shown(None, ""), "127.0.0.1:9300");
        assert_eq!(shown(None, "10.0.0.7:9200"), "10.0.0.7:9300");
        assert_eq!(shown(None, "[fd00::7]:9200"), "[fd00::7]:9300");
        assert_eq!(shown(Some("db.local"), "10.0.0.7:9200"), "db.local:9300");
        assert_eq!(shown(Some("fd00::8"), "10.0.0.7:9200"), "[fd00::8]:9300");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn startup_convert_local_replays_and_flushes_wal_before_splitting() {
        use super::*;
        use quorix_common::{MetadataStore, SHARD_PLACEMENT_VERSION, ShardMath};
        use quorix_http::{RefreshPolicy, WriteOptions};

        let base = std::env::temp_dir().join(format!(
            "quorix-convert-wal-replay-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("base dir");
        let node_id = NodeId::new("a").expect("node id");
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            IndexUuid::from_bytes([1; 16]),
            "conv-wal",
        ));
        let make_node = || ClusterNode {
            id: node_id.clone(),
            raft_id: ClusterNode::raft_id_for(&node_id),
            name: "a".to_owned(),
            control_addr: "127.0.0.1:9301".to_owned(),
            data_addr: "127.0.0.1:9300".to_owned(),
            http_addr: "127.0.0.1:9200".to_owned(),
            roles: vec!["data".to_owned()],
            version: "1.0.0".to_owned(),
            attributes: std::collections::BTreeMap::new(),
            present: true,
            placement_version: SHARD_PLACEMENT_VERSION,
            process_id: "a-1".to_owned(),
        };
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined { node: make_node() })
            .expect("join");
        store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: 1,
                nodes: vec![node_id.clone()],
            })
            .expect("v1");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined { node: make_node() })
            .expect("rejoin");
        store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: SHARD_PLACEMENT_VERSION,
                nodes: vec![node_id.clone()],
            })
            .expect("v2");
        let io = Arc::new(NativeStorageIo::default_new().expect("io"));
        let buf_pool = AlignedBufPool::new();
        let persistence = Arc::new(DiskNodePersistence::new(
            io,
            buf_pool,
            tokio::runtime::Handle::current(),
            vec![base.clone()],
            1024 * 1024,
        ));
        let engine_store = EngineMetadataStore::from_local(Arc::clone(&store));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = quorix_http::engine_with_engine_store_and_persistence(
            engine_store,
            pools,
            8 * 1024 * 1024,
            Some(Arc::clone(&persistence) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        engine.set_cluster(Arc::new(
            quorix_http::cluster_service::StandaloneCluster::new(node_id.clone()),
        ));
        let uuid = quorix_common::IndexUuid::from_bytes([0xC1; 16]);
        store
            .apply_delta_sync(ClusterStateDelta::CreateIndex {
                uuid,
                name: "conv".to_owned(),
                settings: quorix_common::IndexSettings::new(2, 0),
                mapping: quorix_common::IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create legacy whole index");
        engine.apply_cluster_state().expect("apply");
        let whole_meta = engine.get_index_metadata("conv").expect("meta");
        let math = ShardMath {
            routing_num_shards: whole_meta.settings.routing_num_shards,
            routing_factor: whole_meta.settings.routing_factor,
            partition_size: 1,
        };
        let id0 = (0..10_000)
            .map(|i| format!("d0-{i}"))
            .find(|s| math.doc_shard(s, None) == 0)
            .expect("id0");
        let id1 = (0..10_000)
            .map(|i| format!("d1-{i}"))
            .find(|s| math.doc_shard(s, None) == 1)
            .expect("id1");
        engine
            .index_doc(
                "conv",
                Some(&id0),
                br#"{"v":0}"#,
                &WriteOptions {
                    refresh: RefreshPolicy::Immediate,
                    ..WriteOptions::default()
                },
            )
            .expect("index flushed doc");
        engine
            .index_doc("conv", Some(&id1), br#"{"v":1}"#, &WriteOptions::default())
            .expect("index wal-only doc");
        let _ = engine.detach_unit_zero(uuid).expect("detach");
        persistence
            .close_shard_handle(ShardKey::whole(uuid))
            .expect("close handle");
        store
            .apply_delta_sync(ClusterStateDelta::ConvertLayout {
                index_uuid: uuid,
                primary_term: whole_meta.allocation.primary_term,
            })
            .expect("convert layout");
        let meta = store
            .current_state()
            .index_by_uuid(&uuid)
            .cloned()
            .expect("split meta");
        let index_dir = persistence.index_dir_for(&meta.name, uuid);
        flush_and_split_whole_copy(&engine, &persistence, &meta, &node_id, &index_dir)
            .expect("replay, flush, and split");
        assert!(matches!(
            crate::split_files::inspect_index_layout(&index_dir).expect("layout"),
            crate::split_files::DiskShardLayout::Split {
                recorded_shards: Some(2),
                highest_shard: 1
            }
        ));
        for unit in 0..2 {
            let _ = restore_local_index(
                &engine,
                &persistence,
                &meta.name,
                ShardKey::new(uuid, unit),
                true,
            )
            .expect("reopen split unit");
        }
        assert!(
            engine
                .get_doc("conv", &id0, true, false)
                .expect("get id0")
                .is_some()
        );
        assert!(
            engine
                .get_doc("conv", &id1, true, false)
                .expect("get id1")
                .is_some()
        );
        persistence.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&base);
    }
}
