//! Quorix node runtime, startup recovery orchestration, and graceful shutdown drain.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use quorix_common::{
    BoxFuture, CircuitBreakerRegistry, IndexUuid, LocalWalMetadataStore, MemoryBudget,
    MetadataStore, OsRng, QuorixError, QuorixResult, ThreadPoolRegistry, detect_memory_limit_bytes,
};
use quorix_http::{
    FullBytesBody, HeaderValue, HttpHandler, HttpRequestContext, HttpSecurityMode,
    HttpServerConfig, LOCATION, NodeHandshakeInfo, NodePersistence, OtlpTracer, QuorixHttpServer,
    Response, ServerHandle, SingleNodeEngine, StatusCode, UnifiedHttpHandler, error_response,
};
use quorix_storage::{AlignedBufPool, NativeStorageIo, ReactorConfig};

use crate::config::{HotReloadableTlsConfig, NodeConfig, format_bytes, metadata_state_dir};
use crate::logging::NodeLogger;
use crate::storage_backend::{DEFAULT_WAL_SEGMENT_BYTES, DiskNodePersistence};

/// Time without bulk writes, refreshes or merges after which idle workers are asked to return
/// their allocator pages.
const MEMORY_TRIM_IDLE_AFTER: Duration = Duration::from_secs(2);
/// Time given to idle workers to collect before the final program-wide purge runs.
const MEMORY_TRIM_SETTLE: Duration = Duration::from_millis(500);

/// Running Quorix server instance (data node or cluster_manager-only tiebreaker).
pub struct QuorixNode {
    config: NodeConfig,
    logger: NodeLogger,
    engine: Option<Arc<SingleNodeEngine>>,
    persistence: Option<Arc<DiskNodePersistence>>,
    refresh_cancel: Option<tokio::sync::watch::Sender<bool>>,
    refresh_task: Option<tokio::task::JoinHandle<()>>,
    server_handle: ServerHandle,
    local_addr: SocketAddr,
}

impl QuorixNode {
    /// Boots the node: detects memory budget, opens metadata & native storage reactor, recovers
    /// indices + `.qseg` segments + trailing WAL records, and binds the HTTP server.
    pub async fn start(config: NodeConfig) -> QuorixResult<Self> {
        let logger = NodeLogger::new(&config.node_name);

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

        if let Some(tls_cfg) = config.transport_tls.clone() {
            let hot_tls = HotReloadableTlsConfig::from_transport_config(tls_cfg)?;
            logger.info(
                "quorix-cli",
                "transport_tls_loaded",
                &[
                    ("subject", &hot_tls.http_resolver.current_subject()),
                    (
                        "generation",
                        &hot_tls.http_resolver.generation().to_string(),
                    ),
                ],
            );
        }

        if config.is_tiebreaker() {
            return Self::start_tiebreaker(config, logger).await;
        }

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

        // Ensure all path.data directories exist and open metadata WAL.
        for dir in &config.path_data {
            std::fs::create_dir_all(dir)?;
        }
        let state_dir = metadata_state_dir(&config.path_data);
        std::fs::create_dir_all(&state_dir)?;
        let cluster_uuid_path = state_dir.join("cluster_uuid");
        let cluster_uuid = load_or_create_cluster_uuid(&cluster_uuid_path)?;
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

        // Initialize native storage reactor & 4KB-aligned buffer pool.
        let reactor_cfg = ReactorConfig::default();
        let io = Arc::new(NativeStorageIo::new(reactor_cfg)?);
        let buf_pool = AlignedBufPool::new();
        let persistence = Arc::new(DiskNodePersistence::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            tokio::runtime::Handle::current(),
            config.path_data.clone(),
            DEFAULT_WAL_SEGMENT_BYTES,
        ));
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
        let engine = SingleNodeEngine::with_store_and_persistence(
            Arc::clone(&store),
            Arc::clone(&pools),
            indexing_buf,
            Some(persistence_dyn),
        )?;
        engine.set_breakers(breakers.clone());
        if let Some(ref repo_path) = config.path_repo {
            engine
                .snapshot_engine()
                .set_allowed_repo_paths([repo_path.clone()]);
        }
        engine.restore_snapshot_repositories()?;

        // Recover all persisted indices, flushed .qseg bundles, and trailing WAL records.
        let cluster_state = store.current_state();
        let mut recovered_indices = 0usize;
        let mut recovered_segments = 0usize;
        let mut replayed_wal_records = 0usize;
        let cluster_indices: Vec<(IndexUuid, String)> = cluster_state
            .indices
            .iter()
            .map(|(uuid, meta)| (*uuid, meta.name.clone()))
            .collect();
        let clustered = !config.discovery_seed_hosts.is_empty()
            || !config.initial_cluster_manager_nodes.is_empty();
        for (uuid, index_name) in cluster_indices {
            // In a cluster, an index whose copies are on other nodes has no files here. A node
            // that runs alone opens every index of its state, also one whose directory is lost.
            if clustered && !persistence.has_local_copy(&index_name, uuid)? {
                continue;
            }
            let rec = persistence.recover_index(&index_name, uuid)?;
            recovered_segments += rec.segment_paths.len();
            replayed_wal_records += rec.wal_records.len();
            engine.restore_index_from_storage(
                &rec.name,
                rec.uuid,
                rec.segment_paths,
                rec.live_docs,
                |path| persistence.open_qseg_mmap(path),
            )?;
            engine.finish_recovery(
                &rec.name,
                rec.committed_max_seq_no,
                rec.primary_term,
                rec.global_checkpoint,
                rec.wal_records,
                !clustered,
            )?;
            recovered_indices += 1;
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
            bootstrap_initial_admin(&engine, &logger)?;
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

        if !config.discovery_seed_hosts.is_empty() {
            logger.warn(
                "quorix-cli",
                "clustering_not_available",
                &[(
                    "reason",
                    "discovery.seed_hosts is set, but this version runs as a single node and does not join other nodes",
                )],
            );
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

        let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), handshake));
        let mut server = QuorixHttpServer::bind(http_cfg, breakers)
            .await?
            .with_observability_engine(Arc::clone(&engine))
            .with_security_mode(security_mode)
            .with_security_store(Arc::clone(engine.security_config_store()));
        server = apply_http_tls(server, &config, &logger)?;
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
        let server_handle = server.start(handler);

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

        Ok(Self {
            config,
            logger,
            engine: Some(engine),
            persistence: Some(persistence),
            refresh_cancel: Some(refresh_cancel),
            refresh_task: Some(refresh_task),
            server_handle,
            local_addr,
        })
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

    async fn start_tiebreaker(config: NodeConfig, logger: NodeLogger) -> QuorixResult<Self> {
        // Tiebreaker nodes hold zero data shards: do not open shard persistence or an engine.
        logger.info(
            "quorix-cli",
            "tiebreaker_boot",
            &[
                ("node", &config.node_name),
                ("roles", &config.node_roles.join(",")),
            ],
        );
        for dir in &config.path_data {
            std::fs::create_dir_all(dir)?;
        }
        let state_dir = metadata_state_dir(&config.path_data);
        std::fs::create_dir_all(&state_dir)?;
        let cluster_uuid = load_or_create_cluster_uuid(&state_dir.join("cluster_uuid"))?;
        let handshake = NodeHandshakeInfo::default()
            .with_cluster_name(&config.cluster_name)
            .with_node_name(&config.node_name)
            .with_cluster_uuid(cluster_uuid.to_hyphenated_string());
        let bind_addr = parse_bind_addr(&config.network_host, config.http_port)?;
        check_security_bind_policy(&logger, &config, bind_addr)?;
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
        let total_mem = config
            .memory_limit_bytes
            .unwrap_or_else(detect_memory_limit_bytes);
        let budget = MemoryBudget::from_total_bytes(total_mem, config.memory_profile);
        let breakers = CircuitBreakerRegistry::from_budget(&budget);
        let mut server = QuorixHttpServer::bind(http_cfg, breakers)
            .await?
            .with_security_mode(security_mode)
            .with_security_store(Arc::new(quorix_security::SecurityConfigStore::new()));
        server = apply_http_tls(server, &config, &logger)?;
        let local_addr = server.local_addr();
        let handler = Arc::new(TiebreakerHttpHandler {
            handshake,
            redirect_host: config.discovery_seed_hosts.first().cloned(),
            http_port: config.http_port,
        });
        let server_handle = server.start(handler);
        logger.info(
            "quorix-cli",
            "http_listening",
            &[
                ("addr", &local_addr.to_string()),
                ("cluster", &config.cluster_name),
                ("role", "tiebreaker"),
            ],
        );
        Ok(Self {
            config,
            logger,
            engine: None,
            persistence: None,
            refresh_cancel: None,
            refresh_task: None,
            server_handle,
            local_addr,
        })
    }

    /// Returns the data engine for data nodes (`None` for cluster_manager-only tiebreakers).
    #[must_use]
    pub fn engine(&self) -> Option<&Arc<SingleNodeEngine>> {
        self.engine.as_ref()
    }

    /// Returns `true` when this node is a cluster_manager-only tiebreaker.
    #[must_use]
    pub fn is_tiebreaker(&self) -> bool {
        self.engine.is_none()
    }

    /// Executes the graceful shutdown drain protocol:
    /// 1. Stops accepting new HTTP connections and drains in-flight requests up to `drain_timeout`.
    /// 2. Flushes all open DWPT buffers to immutable `.qseg` bundles + `commit_<gen>.qmeta` + `fsync(dir)`.
    /// 3. Cleanly shuts down all per-shard WAL writer tasks.
    pub async fn shutdown_gracefully(self, drain_timeout: Duration) -> QuorixResult<()> {
        self.logger.info(
            "quorix-cli",
            "shutdown_drain_start",
            &[("timeout_ms", &drain_timeout.as_millis().to_string())],
        );

        self.server_handle.shutdown_handle().shutdown();
        match tokio::time::timeout(drain_timeout, self.server_handle.shutdown_and_wait()).await {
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

        // Stop periodic refresh scheduler before final drain/flush.
        if let Some(cancel) = self.refresh_cancel {
            let _ = cancel.send(true);
        }
        if let Some(task) = self.refresh_task {
            let _ = task.await;
        }

        // Flush all open DWPT buffers to durable .qseg + commit_<gen>.qmeta.
        if let Some(engine) = self.engine.as_ref() {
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
            if let Some(engine) = self.engine.as_ref() {
                engine.plugin_registry().persist_all_plugin_state()?;
            }
        }

        // Shut down all WAL writer tasks.
        if let Some(persistence) = self.persistence.as_ref() {
            persistence.shutdown_all_wals()?;
        }
        self.logger
            .info("quorix-cli", "shutdown_complete", &[("exit_code", "0")]);
        Ok(())
    }
}

struct TiebreakerHttpHandler {
    handshake: NodeHandshakeInfo,
    redirect_host: Option<String>,
    http_port: u16,
}

impl HttpHandler for TiebreakerHttpHandler {
    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>> {
        let handshake = self.handshake.clone();
        let redirect_host = self.redirect_host.clone();
        let http_port = self.http_port;
        Box::pin(async move {
            if ctx.matched.route.operation_group == "info" {
                return handshake.to_response();
            }
            let Some(host) = redirect_host else {
                return error_response(&QuorixError::ServiceUnavailable {
                    reason: "tiebreaker node redirects data requests to a healthy data node"
                        .to_owned(),
                });
            };
            let target = if host.contains(':') {
                host
            } else {
                format!("{host}:{http_port}")
            };
            let path = match ctx.uri.path_and_query() {
                Some(pq) => pq.as_str(),
                None => ctx.uri.path(),
            };
            let location = format!("http://{target}{path}");
            let mut resp = Response::new(FullBytesBody::new(
                format!(
                    "{{\"error\":\"tiebreaker node redirects data requests to a data node\",\"location\":\"{location}\"}}"
                )
                .into_bytes(),
            ));
            *resp.status_mut() = StatusCode::TEMPORARY_REDIRECT;
            if let Ok(value) = HeaderValue::from_str(&location) {
                resp.headers_mut().insert(LOCATION, value);
            }
            resp
        })
    }
}

pub(crate) fn with_configured_http_tls(
    mut server: QuorixHttpServer,
    config: &NodeConfig,
) -> QuorixResult<QuorixHttpServer> {
    let Some(tls) = config.http_tls.as_ref() else {
        return Ok(server);
    };
    let resolver = Arc::new(quorix_security::HotReloadCertResolver::from_files(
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
        Some(path) => Some(std::fs::read(path).map_err(|err| QuorixError::Io {
            reason: format!("failed to read HTTP TLS CA {}: {err}", path.display()),
            caused_by: None,
        })?),
        None => None,
    };
    server = server.with_tls(&tls_cfg, resolver, trusted_ca.as_deref())?;
    Ok(server)
}

fn apply_http_tls(
    server: QuorixHttpServer,
    config: &NodeConfig,
    logger: &NodeLogger,
) -> QuorixResult<QuorixHttpServer> {
    let server = with_configured_http_tls(server, config)?;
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
    Ok(server)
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

fn load_or_create_cluster_uuid(path: &std::path::Path) -> QuorixResult<IndexUuid> {
    if let Ok(content) = std::fs::read_to_string(path)
        && let Some(bytes) = parse_hyphenated_uuid(content.trim())
    {
        return Ok(IndexUuid::from_bytes(bytes));
    }
    let uuid = IndexUuid::generate(&mut OsRng::new());
    std::fs::write(path, uuid.to_hyphenated_string())?;
    Ok(uuid)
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
            path_repo: Some(allowed.clone()),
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
}
