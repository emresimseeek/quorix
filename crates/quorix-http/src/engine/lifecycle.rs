use super::*;

impl SingleNodeEngine {
    /// Returns the dangling indices registry attached to this engine.
    #[must_use]
    pub const fn dangling_indices(&self) -> &Arc<quorix_cluster::DanglingIndicesManager> {
        &self.dangling_indices
    }

    /// Returns the remote-cluster (CCS) registry attached to this engine.
    #[must_use]
    pub const fn remote_clusters(&self) -> &Arc<RemoteClusterRegistry> {
        &self.remote_clusters
    }

    /// Returns the remote-cluster runtime (allowlist, static seeds, credentials).
    #[must_use]
    pub const fn remote_cluster_runtime(
        &self,
    ) -> &Arc<crate::remote_clusters::RemoteClusterRuntime> {
        &self.remote_cluster_runtime
    }

    /// Sets `cluster.remote.allowlist` for runtime-configured remote cluster addresses.
    pub fn set_remote_cluster_allowlist(&self, patterns: Vec<String>) {
        self.remote_cluster_runtime.set_allowlist(patterns);
    }

    /// Takes the disk watermarks of the node's configuration: the defaults where no cluster
    /// setting is set.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::IllegalArgument`] for a value that is no watermark, a mix of
    /// percentages and sizes, or watermarks in the wrong order.
    pub fn set_node_disk_watermarks(
        &self,
        low: &str,
        high: &str,
        flood_stage: &str,
    ) -> QuorixResult<()> {
        quorix_common::DiskWatermarks::parse(low, high, flood_stage)
            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
        let _ = self
            .node_disk_watermarks
            .set([low, high, flood_stage].map(str::to_owned));
        Ok(())
    }

    /// Sets the node-level default for `action.auto_create_index`.
    pub fn set_node_auto_create_index(&self, value: String) -> QuorixResult<()> {
        crate::cluster_settings::parse_auto_create_value(&value)?;
        *self
            .node_auto_create_index
            .write()
            .unwrap_or_else(|p| p.into_inner()) = Some(value);
        Ok(())
    }

    /// Returns the node-level default for `action.auto_create_index`, if configured.
    #[must_use]
    pub fn node_auto_create_index(&self) -> Option<String> {
        self.node_auto_create_index
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Sets credentials loaded from node config file or environment for remote clusters.
    pub fn set_remote_cluster_credentials(
        &self,
        creds: BTreeMap<String, crate::remote_clusters::RemoteClusterCredentials>,
    ) {
        self.remote_cluster_runtime.set_credentials(creds);
    }

    /// Registers a static remote cluster from node startup config and trusts its seed authorities
    /// for that alias.
    pub fn register_static_remote_cluster(
        &self,
        config: quorix_cluster::RemoteClusterConfig,
    ) -> QuorixResult<()> {
        self.remote_cluster_runtime
            .register_static(&self.remote_clusters, config)
    }

    /// Registers a remote cluster in the CCS registry.
    pub fn register_remote_cluster(
        &self,
        config: quorix_cluster::RemoteClusterConfig,
    ) -> QuorixResult<()> {
        self.remote_clusters.register(config)
    }

    /// Returns the Cross-Cluster Replication (CCR) manager attached to this engine.
    #[must_use]
    pub const fn ccr(&self) -> &Arc<CcrReplicationManager> {
        &self.ccr_replication
    }

    /// Alias for [`Self::ccr`].
    #[must_use]
    pub const fn ccr_replication(&self) -> &Arc<CcrReplicationManager> {
        &self.ccr_replication
    }

    /// Returns the Workload Management (WLM) manager attached to this engine.
    #[must_use]
    pub const fn wlm(&self) -> &Arc<WlmManager> {
        &self.wlm
    }

    /// Returns the auxiliary cluster admin state (voting exclusions, decommission awareness).
    #[must_use]
    pub const fn cluster_admin(&self) -> &Arc<crate::engine_state::ClusterAdminState> {
        &self.cluster_admin
    }

    /// Returns the balanced shard allocator attached to this engine.
    #[must_use]
    pub const fn shard_allocator(&self) -> &Arc<quorix_cluster::BalancedShardAllocator> {
        &self.shard_allocator
    }

    /// Returns the disk watermark monitor attached to this engine.
    #[must_use]
    pub const fn watermark_monitor(&self) -> &Arc<quorix_cluster::WatermarkMonitor> {
        &self.watermark_monitor
    }

    /// Registers the remote-store restore hook triggered by `POST /_remotestore/_restore`.
    pub fn set_remote_store_restore_coordinator(
        &self,
        coordinator: Option<Arc<dyn RemoteStoreRestoreCoordinator>>,
    ) {
        *self
            .remote_store_restore
            .write()
            .unwrap_or_else(|e| e.into_inner()) = coordinator;
    }

    /// Registers a concrete remote-store restore hook implementation.
    pub fn register_remote_store_restore_coordinator<C>(&self, coordinator: Arc<C>)
    where
        C: RemoteStoreRestoreCoordinator + 'static,
    {
        let coordinator: Arc<dyn RemoteStoreRestoreCoordinator> = coordinator;
        self.set_remote_store_restore_coordinator(Some(coordinator));
    }

    /// Clears any registered remote-store restore hook.
    pub fn clear_remote_store_restore_coordinator(&self) {
        self.set_remote_store_restore_coordinator(None);
    }

    /// Returns the registered remote-store restore hook, if any.
    #[must_use]
    pub fn remote_store_restore_coordinator(
        &self,
    ) -> Option<Arc<dyn RemoteStoreRestoreCoordinator>> {
        self.remote_store_restore
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns remote-store upload/download/restore telemetry from the registered hook.
    #[must_use]
    pub fn remote_store_stats(&self) -> RemoteStoreStats {
        self.remote_store_restore_coordinator()
            .map_or_else(RemoteStoreStats::default, |hook| hook.stats())
    }

    /// Registers (or replaces) the pull-ingestion controller for one index.
    pub fn register_pull_ingestion_index(&self, index: Arc<PullIngestionIndex>) {
        let name = index.index_name().to_owned();
        self.pull_ingestion
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name, index);
    }

    /// Returns the registered pull-ingestion controller for `name`, if any.
    #[must_use]
    pub fn pull_ingestion_index(&self, name: &str) -> Option<Arc<PullIngestionIndex>> {
        self.pull_ingestion
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .cloned()
    }

    /// Returns the existing pull-ingestion controller for `name`, creating an empty one if absent.
    #[must_use]
    pub fn ensure_pull_ingestion_index(&self, name: &str) -> Arc<PullIngestionIndex> {
        if let Some(existing) = self.pull_ingestion_index(name) {
            return existing;
        }
        let mut guard = self
            .pull_ingestion
            .write()
            .unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            guard
                .entry(name.to_owned())
                .or_insert_with(|| Arc::new(PullIngestionIndex::new(name))),
        )
    }

    /// Registers an object-safe shard handle under `index_name`.
    pub fn register_pull_ingestion_shard_handle(
        &self,
        index_name: &str,
        shard: Arc<dyn PullIngestionShard>,
    ) {
        self.ensure_pull_ingestion_index(index_name)
            .insert_shard_handle(shard);
    }

    /// Registers a concrete [`ShardPullPoller`] for its configured index.
    pub fn register_pull_ingestion_shard<S: StorageIo>(&self, poller: Arc<ShardPullPoller<S>>) {
        let index_name = poller.config().index_name.clone();
        let handle: Arc<dyn PullIngestionShard> = poller;
        self.register_pull_ingestion_shard_handle(&index_name, handle);
    }

    /// Opens (recovering the durable offset checkpoint) and registers a pull-ingestion poller
    /// backed by the engine's document indexing sink.
    pub async fn register_pull_ingestion_poller<S: StorageIo>(
        self: &Arc<Self>,
        io: Arc<S>,
        shard_dir: PathBuf,
        config: PullIngestionConfig,
        source: Arc<dyn PullIngestionSource>,
    ) -> QuorixResult<Arc<ShardPullPoller<S>>> {
        let sink = engine_ingest_sink(self);
        let poller = Arc::new(ShardPullPoller::open(io, shard_dir, config, source, sink).await?);
        self.register_pull_ingestion_shard(Arc::clone(&poller));
        Ok(poller)
    }

    /// Convenience: opens and registers a poller over the engine's shared `SimStorageIo`.
    pub async fn configure_pull_ingestion(
        self: &Arc<Self>,
        config: PullIngestionConfig,
        source: Arc<dyn PullIngestionSource>,
    ) -> QuorixResult<Arc<ShardPullPoller<SimStorageIo>>> {
        let dir = PathBuf::from(format!(
            "/pull_ingestion/{}/shard_{}",
            config.index_name, config.shard_id
        ));
        self.pull_ingestion_storage.create_dir_all(&dir)?;
        self.register_pull_ingestion_poller(
            Arc::clone(&self.pull_ingestion_storage),
            dir,
            config,
            source,
        )
        .await
    }

    /// Returns the pull-ingestion state snapshots for an existing index.
    #[must_use]
    pub fn pull_ingestion_state(&self, index: &str) -> Vec<quorix_cluster::ShardIngestionState> {
        self.ensure_pull_ingestion_index(index).state_snapshot()
    }

    /// Pauses all pull-ingestion shard pollers for `index`.
    pub async fn pause_pull_ingestion(
        &self,
        index: &str,
    ) -> QuorixResult<Vec<quorix_cluster::ShardIngestionState>> {
        self.ensure_pull_ingestion_index(index).pause_all().await
    }

    /// Resumes all pull-ingestion shard pollers for `index` with optional reset settings.
    pub async fn resume_pull_ingestion(
        &self,
        index: &str,
        resets: &BTreeMap<u32, quorix_cluster::PointerInitReset>,
    ) -> QuorixResult<Vec<quorix_cluster::ShardIngestionState>> {
        self.ensure_pull_ingestion_index(index)
            .resume_all(resets)
            .await
    }

    /// Attaches or clears the optional [`quorix_security::CoordinatorFreshnessGuard`] used in
    /// clustered/security mode to enforce fail-closed `last_leader_contact_ms` checks.
    ///
    /// When unset (the default), a node that cannot reach the cluster manager keeps applying the
    /// last known committed configuration.
    pub fn set_security_freshness_guard(
        &self,
        guard: Option<Arc<quorix_security::CoordinatorFreshnessGuard>>,
    ) {
        *self
            .security_freshness_guard
            .write()
            .unwrap_or_else(|e| e.into_inner()) = guard;
    }

    /// Returns the optional [`quorix_security::CoordinatorFreshnessGuard`] attached to this
    /// engine.
    #[must_use]
    pub fn security_freshness_guard(
        &self,
    ) -> Option<Arc<quorix_security::CoordinatorFreshnessGuard>> {
        self.security_freshness_guard
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns the shared security configuration store backing `/_plugins/_security/api/*` and
    /// `/_opendistro/_security/api/*`.
    #[must_use]
    pub const fn security_config_store(&self) -> &Arc<quorix_security::SecurityConfigStore> {
        &self.security_config_store
    }

    /// Attaches the HTTP security state so background tasks can validate live credentials.
    pub fn set_http_security_state(&self, state: Arc<crate::security_gate::HttpSecurityState>) {
        *self
            .http_security
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Some(state);
    }

    /// Returns whether HTTP authentication/RBAC is currently enforced on this engine.
    pub(crate) fn is_security_enforced(&self) -> bool {
        self.http_security_state()
            .is_some_and(|state| state.mode() == crate::security_gate::HttpSecurityMode::Enforced)
    }

    /// Returns the attached HTTP security state, when one has been bound.
    pub(crate) fn http_security_state(
        &self,
    ) -> Option<Arc<crate::security_gate::HttpSecurityState>> {
        self.http_security
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Shares an external [`CircuitBreakerRegistry`] with the engine for aggregation and cache
    /// accounting, failing without dropping prior reservations if the new breaker refuses them.
    pub fn try_set_breakers(&self, breakers: CircuitBreakerRegistry) -> QuorixResult<()> {
        self.flushed_budget.bind_breakers(breakers.clone())?;
        *self.breakers.write().unwrap_or_else(|e| e.into_inner()) = breakers.clone();
        self.coordinator.set_breakers(breakers.clone());
        self.filter_cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .bind_breakers(breakers.clone());
        self.request_cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .bind_breakers(breakers.clone());
        self.term_dict_caches.bind_breakers(&breakers);
        self.segment_filter_cache.bind_breakers(&breakers);
        let indices = self.indices.read().unwrap_or_else(|e| e.into_inner());
        for units in indices.values() {
            for shard in units {
                shard
                    .readers
                    .set_term_dict_caches(Arc::clone(&self.term_dict_caches));
                shard
                    .readers
                    .set_filter_cache_slot(Arc::new(self.segment_filter_cache.clone()));
                shard
                    .readers
                    .set_request_cache(Arc::downgrade(&self.request_cache));
                shard.readers.set_breakers(breakers.clone());
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn set_breakers(&self, breakers: CircuitBreakerRegistry) {
        self.try_set_breakers(breakers)
            .expect("bind engine breakers");
    }

    /// Returns a cloned handle to the node's circuit breaker registry.
    pub(crate) fn breakers(&self) -> CircuitBreakerRegistry {
        self.breakers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(crate) fn breaker_registry(&self) -> CircuitBreakerRegistry {
        let registry = self
            .breakers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        registry.set_bucket_limit(self.max_buckets());
        registry
    }

    /// Returns the shared ML Commons state store backing `/_plugins/_ml/*`.
    #[must_use]
    pub const fn ml_state(&self) -> &Arc<crate::ml_state::MlHttpState> {
        &self.ml_state
    }

    /// Returns the shared ML connector runtime backing outbound remote model calls.
    #[must_use]
    pub const fn ml_runtime(&self) -> &Arc<crate::ml_runtime::MlRuntime> {
        &self.ml_runtime
    }

    /// Configures the envelope-encryption KMS provider used for ML connector credentials.
    pub fn set_ml_kms(&self, kms: Arc<dyn quorix_plugins::quorix_ml::KeyEncryptionProvider>) {
        self.ml_runtime.set_kms(kms);
    }

    /// Configures the local node roles enforced when decrypting ML connector credentials.
    pub fn set_ml_node_roles(&self, roles: quorix_plugins::quorix_ml::NodeRoleSet) {
        self.ml_runtime.set_node_roles(roles);
    }

    /// Applies node-level `plugins.ml_commons.*` defaults from `quorix.yml`, letting committed
    /// cluster settings override them.
    pub fn apply_ml_node_defaults(
        &self,
        defaults: crate::ml_runtime::MlNodeDefaults,
    ) -> QuorixResult<()> {
        let settings = self
            .cluster_settings
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        self.ml_runtime.apply_node_defaults(defaults, &settings)
    }

    /// Attaches a Tokio runtime handle for synchronous ML connector call sites.
    pub fn set_ml_runtime_handle(&self, handle: tokio::runtime::Handle) {
        self.ml_runtime.set_runtime_handle(handle);
    }

    pub(crate) fn check_write_allowed(&self, meta: &IndexMetadata) -> QuorixResult<()> {
        self.check_write_allowed_for_opts(meta, None)
    }

    pub(crate) fn check_write_allowed_for_opts(
        &self,
        meta: &IndexMetadata,
        resize_copy_target: Option<IndexUuid>,
    ) -> QuorixResult<()> {
        crate::indices_ops::check_write_allowed_with_resize(meta, resize_copy_target)?;
        self.check_primaries_for_write(meta)
    }

    /// Creates an engine with default thread pools sized to available cores.
    pub fn new() -> QuorixResult<Arc<Self>> {
        let cores = std::thread::available_parallelism().map_or(2, std::num::NonZero::get);
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(
            cores.clamp(2, 8),
        )?);
        Self::with_pools(pools)
    }

    /// Creates an engine over caller-supplied [`ThreadPoolRegistry`].
    pub fn with_pools(pools: Arc<ThreadPoolRegistry>) -> QuorixResult<Arc<Self>> {
        let cluster_uuid = fresh_uuid();
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            cluster_uuid,
            "quorix-single-node",
        ));
        Self::with_store_and_persistence(store, pools, DEFAULT_INDEXING_BUFFER_BYTES, None)
    }

    /// Creates an engine backed by a caller-supplied [`LocalWalMetadataStore`], thread pools,
    /// indexing buffer limit, and optional [`NodePersistence`] durability hook.
    pub fn with_store_and_persistence(
        store: Arc<LocalWalMetadataStore>,
        pools: Arc<ThreadPoolRegistry>,
        indexing_buffer_bytes: usize,
        persistence: Option<Arc<dyn NodePersistence>>,
    ) -> QuorixResult<Arc<Self>> {
        // A node that runs alone forgets its transient settings when it restarts.
        Self::forget_transient_settings(&EngineMetadataStore::from_local(Arc::clone(&store)))?;
        Self::with_engine_store_and_persistence(
            EngineMetadataStore::from_local(store),
            pools,
            indexing_buffer_bytes,
            persistence,
        )
    }

    /// Drops the transient cluster settings that a store kept from the run before; a node that
    /// starts without other nodes to hold them calls this before it builds its engine.
    pub fn forget_transient_settings(store: &EngineMetadataStore) -> QuorixResult<()> {
        store.apply_delta_sync(ClusterStateDelta::DeleteCustom {
            kind: crate::durable_state::KIND_CLUSTER_SETTINGS.to_owned(),
            id: crate::durable_state::CLUSTER_SETTINGS_TRANSIENT_ID.to_owned(),
        })?;
        Ok(())
    }

    /// Creates an engine backed by a type-erased synchronous metadata store (for example a
    /// Raft/OpenRaft cluster adapter).
    pub fn with_engine_store_and_persistence(
        store: Arc<EngineMetadataStore>,
        pools: Arc<ThreadPoolRegistry>,
        indexing_buffer_bytes: usize,
        persistence: Option<Arc<dyn NodePersistence>>,
    ) -> QuorixResult<Arc<Self>> {
        #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
        let ltr_engine = Arc::new(quorix_plugins::LtrEngine::new_in_memory());
        #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
        let (ism_clock, clock, ism_backend, ism_engine, plugin_registry, job_hooks) = {
            let ism_clock = Arc::new(crate::engine_state::SingleNodeIsmClock::new());
            let clock: Arc<dyn QuorixClock> = Arc::clone(&ism_clock) as Arc<dyn QuorixClock>;
            let ism_backend = Arc::new(crate::ism_live_backend::SingleNodeIsmBackend::new(
                Arc::clone(&clock),
            ));
            let lock_store = crate::ism_live_backend::live_ism_lock_store(Arc::clone(&clock));
            let node_id =
                quorix_common::NodeId::new("local-node").expect("static local node id is valid");
            let sm_engine = Arc::new(quorix_plugins::SmEngine::new(
                Arc::clone(&clock),
                Arc::clone(&lock_store) as Arc<dyn quorix_plugins::scheduler::JobLockStore>,
                node_id.clone(),
            ));
            let ism_engine = Arc::new(quorix_plugins::IsmEngine::new(
                Arc::clone(&ism_backend) as Arc<dyn quorix_plugins::IsmClusterBackend>,
                lock_store,
                node_id,
                Arc::clone(&clock),
            ));
            let ism_router: Arc<dyn quorix_plugins::PluginRouter> =
                Arc::new(quorix_plugins::IsmPluginRouter::with_sm_engine(
                    Arc::clone(&ism_engine),
                    Arc::clone(&sm_engine),
                ));
            let plugin_registry = Arc::new(crate::ism_live_backend::compiled_registry_with_ism(
                ism_router,
                &ism_backend,
                sm_engine,
                #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
                Arc::clone(&ltr_engine),
            ));
            let job_hooks = crate::alerting_jobs::JobHooks::new();
            job_hooks.register(&plugin_registry, &ism_backend);
            (
                ism_clock,
                clock,
                ism_backend,
                ism_engine,
                plugin_registry,
                job_hooks,
            )
        };
        #[cfg(not(any(feature = "all-plugins", feature = "plugin-ism")))]
        let (clock, plugin_registry): (
            Arc<dyn QuorixClock>,
            Arc<quorix_plugins::PluginRegistry>,
        ) = (
            Arc::new(quorix_common::SystemClock::new()),
            Arc::new(quorix_plugins::PluginRegistry::with_compiled_plugins()),
        );

        let initial_breakers = {
            let budget = MemoryBudget::from_total_bytes(
                quorix_common::detect_memory_limit_bytes(),
                MemoryProfile::Balanced,
            );
            CircuitBreakerRegistry::from_budget(&budget)
        };
        let flushed_budget = FlushedReadersBudget::for_breakers(&initial_breakers);
        let untracked_retained_budget = Arc::new(crate::replication::UntrackedBudget::new(
            crate::replication::UNTRACKED_RETAINED_MAX_BYTES,
        ));

        let engine = Arc::new(Self {
            store,
            persistence,
            indices: RwLock::new(BTreeMap::new()),
            multi_shard_indices: RwLock::new(BTreeSet::new()),
            cluster_settings: RwLock::new(ClusterSettings::default()),
            node_auto_create_index: RwLock::new(None),
            node_disk_watermarks: std::sync::OnceLock::new(),
            allocation: crate::allocation::Ledger::new(),
            closed_shards: RwLock::default(),
            closed_attempt: Mutex::default(),
            async_searches: crate::async_search::AsyncSearchStore::default(),
            coordinator: LocalSearchCoordinator::new(Arc::clone(&pools)),
            pools: Arc::clone(&pools),
            analyzers: AnalyzerRegistry::shared_builtins(),
            legacy_analyzers: Arc::new(AnalyzerRegistry::with_builtins_version(
                quorix_analysis::LEGACY_ANALYSIS_VERSION,
            )),
            index_analyzers: RwLock::new(BTreeMap::new()),
            knn_cache: Arc::new(quorix_index::KnnGraphCache::from_profile(
                quorix_common::MemoryProfile::Balanced,
            )),
            hnsw_thread_budget: Arc::new(quorix_index::HnswThreadBudget::new()),
            knn_models: RwLock::new(BTreeMap::new()),
            unreadable_knn_models: RwLock::new(BTreeMap::new()),
            search_pipelines: RwLock::new(BTreeMap::new()),
            unreadable_search_pipelines: RwLock::new(BTreeMap::new()),
            search_contexts: Arc::new(SnapshotContextRegistry::new(
                SnapshotRegistryConfig::default(),
            )),
            script_cache: Arc::new(quorix_search::quorix_painless::ScriptCache::new()),
            stored_scripts: RwLock::new(BTreeMap::new()),
            unreadable_stored_scripts: RwLock::new(BTreeMap::new()),
            unreadable_datasources: RwLock::new(BTreeMap::new()),
            unreadable_snapshot_repos: RwLock::new(BTreeMap::new()),
            neural_stats: Arc::new(crate::engine_state::NeuralStats::default()),
            embedding_provider: RwLock::new(None),
            neural_provider: RwLock::new(None),
            dangling_indices: Arc::new(quorix_cluster::DanglingIndicesManager::new()),
            replication_hook: std::sync::OnceLock::new(),
            node_steps: crate::engine_state::Contexts::default(),
            remote_scroll_contexts: crate::engine_state::Contexts::default(),
            remote_pit_contexts: crate::engine_state::Contexts::default(),
            sql_scan_steps: crate::engine_state::Contexts::default(),
            request_stats: crate::request_phases::RequestStats::default(),
            node_steps_enabled: std::sync::atomic::AtomicBool::new(false),
            remote_writer: std::sync::OnceLock::new(),
            recoveries: Mutex::new(HashMap::new()),
            reopening_wal: Mutex::new(std::collections::HashSet::new()),
            self_weak: std::sync::OnceLock::new(),
            pending_noops: AtomicUsize::new(0),
            remote_clusters: Arc::new(RemoteClusterRegistry::new()),
            remote_cluster_runtime: Arc::new(crate::remote_clusters::RemoteClusterRuntime::new()),
            ccr_replication: Arc::new(CcrReplicationManager::new()),
            wlm: Arc::new(WlmManager::new()),
            cluster: RwLock::new(Arc::new(
                crate::cluster_service::StandaloneCluster::unnamed(),
            )),
            follow: crate::state_follow::FollowState::default(),
            cluster_admin: Arc::new(crate::engine_state::ClusterAdminState::new()),
            shard_allocator: Arc::new(quorix_cluster::BalancedShardAllocator::default()),
            watermark_monitor: Arc::new(quorix_cluster::WatermarkMonitor::default()),
            remote_store_restore: RwLock::new(None),
            pull_ingestion: RwLock::new(BTreeMap::new()),
            pull_ingestion_storage: Arc::new(SimStorageIo::new()),
            security_freshness_guard: RwLock::new(None),
            security_config_store: Arc::new(quorix_security::SecurityConfigStore::new()),
            http_security: RwLock::new(None),
            breakers: RwLock::new(initial_breakers),
            ml_state: Arc::new(crate::ml_state::MlHttpState::new()),
            ml_runtime: {
                let runtime = crate::ml_runtime::MlRuntime::new();
                runtime.set_max_sync_waiters(crate::ml_runtime::default_sync_waiters_for_pools(
                    &pools,
                ));
                Arc::new(runtime)
            },
            sql_ppl_service: Arc::new(quorix_plugins::quorix_sql_ppl::SqlPplService::new()),
            plugin_registry,
            job_round_lock: std::sync::Mutex::new(()),
            resize_tracker: Arc::new(crate::indices_ops::ResizeTracker::new(
                quorix_common::NodeId::new("local")
                    .unwrap_or_else(|_| quorix_common::NodeId::new("n").expect("id")),
                fresh_uuid().to_hyphenated_string(),
            )),
            clock,
            #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
            ism_clock,
            #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
            ism_backend: Arc::clone(&ism_backend),
            #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
            ism_engine,
            #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
            job_hooks: Arc::clone(&job_hooks),
            #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
            scheduled_jobs_hook: Arc::new(crate::alerting_jobs::DefaultScheduledJobsHook),
            #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
            ltr_engine,
            #[cfg(any(feature = "all-plugins", feature = "plugin-relevance"))]
            top_queries_tracker: Arc::new(quorix_plugins::TopQueriesTracker::default()),
            snapshot_engine: Arc::new(quorix_plugins::SnapshotEngine::default()),
            filter_cache: Arc::new(RwLock::new(FilterCache::with_budget(
                &MemoryBudget::from_total_bytes(
                    quorix_common::detect_memory_limit_bytes(),
                    MemoryProfile::Balanced,
                ),
            ))),
            request_cache: Arc::new(RwLock::new(RequestCache::with_budget(
                &MemoryBudget::from_total_bytes(
                    quorix_common::detect_memory_limit_bytes(),
                    MemoryProfile::Balanced,
                ),
            ))),
            term_dict_caches: Arc::new(quorix_index::TermDictCaches::with_default_budget()),
            segment_filter_cache: quorix_query::SegmentFilterCache::for_memory_limit(
                quorix_common::detect_memory_limit_bytes(),
            ),
            rollup_flag_seen: AtomicU64::new(0),
            indexing_buffer_bytes: indexing_buffer_bytes.max(1024 * 1024),
            write_budget: quorix_index::NodeWriteBudget::new(
                indexing_buffer_bytes.max(1024 * 1024),
            ),
            doc_locks: Arc::new(quorix_index::DocIdLockTable::new()),
            flushed_budget,
            untracked_retained_budget,
            pressure_waiters: AtomicUsize::new(0),
            #[cfg(test)]
            test_pressure_override: Mutex::new(None),
            #[cfg(test)]
            test_pressure_gate: Mutex::new(None),
            #[cfg(test)]
            test_pressure_waiters_full: tokio::sync::Notify::new(),
            #[cfg(test)]
            test_before_pressure_flush: Mutex::new(None),
            started: Instant::now(),
            hooks: crate::engine_hooks::EngineHooks::default(),
        });
        #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
        {
            ism_backend.bind(&engine);
            job_hooks.bind(&engine);
        }
        engine.coordinator.set_breakers(engine.breaker_registry());
        engine.load_durable_state()?;
        crate::engine_wire::wire_default_hooks(&engine)?;
        let _ = engine.self_weak.set(Arc::downgrade(&engine));
        Ok(engine)
    }

    /// Returns the shared [`ThreadPoolRegistry`].
    #[must_use]
    pub fn pools(&self) -> &Arc<ThreadPoolRegistry> {
        &self.pools
    }

    /// Returns the shared [`PluginRegistry`](quorix_plugins::PluginRegistry) backing
    /// `/_cat/plugins`, `/_nodes/plugins`, and dynamic `/_plugins/*` dispatch.
    #[must_use]
    pub fn plugin_registry(&self) -> &Arc<quorix_plugins::PluginRegistry> {
        &self.plugin_registry
    }

    /// Returns what the scheduled monitors and detectors of this node need.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub(crate) fn job_hooks(&self) -> &Arc<crate::alerting_jobs::JobHooks> {
        &self.job_hooks
    }

    /// Runs the monitors, workflows and anomaly detectors that are due at `now_ms`, and returns
    /// when the round is done. Does nothing on a node that is not the leader or has no jobs.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub fn run_scheduled_jobs(self: &Arc<Self>, now_ms: u64) {
        self.scheduled_jobs_hook.run_due(self, now_ms);
    }

    /// Returns the live ISM engine wired to this node's index/alias state.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    #[must_use]
    pub fn ism_engine(&self) -> Arc<quorix_plugins::IsmEngine> {
        Arc::clone(&self.ism_engine)
    }

    /// Returns the live ISM backend wired to this node.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    #[must_use]
    pub fn ism_backend(&self) -> Arc<crate::ism_live_backend::SingleNodeIsmBackend> {
        Arc::clone(&self.ism_backend)
    }

    /// Runs one ISM tick at the current live ISM clock.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    #[must_use]
    pub fn tick_ism(&self) -> quorix_plugins::IsmTickReport {
        self.ism_engine.tick()
    }

    /// Runs one ISM tick at an explicit Unix epoch timestamp in milliseconds.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    #[must_use]
    pub fn tick_ism_at(&self, now_ms: u64) -> quorix_plugins::IsmTickReport {
        self.ism_engine.tick_at(now_ms)
    }

    /// Advances the live ISM simulated clock by `delta_ms` milliseconds.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub fn advance_ism_clock_ms(&self, delta_ms: u64) {
        self.ism_clock.advance_ms(delta_ms);
    }

    /// Returns the shared [`TopQueriesTracker`](quorix_plugins::TopQueriesTracker) backing
    /// `GET /_insights/top_queries`.
    #[cfg(any(feature = "all-plugins", feature = "plugin-relevance"))]
    #[must_use]
    pub fn top_queries_tracker(&self) -> &Arc<quorix_plugins::TopQueriesTracker> {
        &self.top_queries_tracker
    }

    /// Returns the shared [`SnapshotEngine`](quorix_plugins::SnapshotEngine) backing
    /// all 16 `/_snapshot*` REST operations.
    #[must_use]
    pub fn snapshot_engine(&self) -> &Arc<quorix_plugins::SnapshotEngine> {
        &self.snapshot_engine
    }

    /// Returns the shared atomic [`NeuralStats`](crate::engine_state::NeuralStats) counters.
    #[must_use]
    pub fn neural_stats(&self) -> &Arc<crate::engine_state::NeuralStats> {
        &self.neural_stats
    }

    /// Configures the [`EmbeddingProvider`](quorix_query::EmbeddingProvider) hook used to rewrite
    /// `neural` queries into `knn` before shard execution.
    pub fn set_embedding_provider(&self, provider: Arc<dyn quorix_query::EmbeddingProvider>) {
        *self
            .embedding_provider
            .write()
            .unwrap_or_else(|p| p.into_inner()) = Some(provider);
    }

    /// Removes the configured [`EmbeddingProvider`](quorix_query::EmbeddingProvider) hook.
    pub fn clear_embedding_provider(&self) {
        *self
            .embedding_provider
            .write()
            .unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Returns the currently configured [`EmbeddingProvider`](quorix_query::EmbeddingProvider), if any.
    #[must_use]
    pub fn embedding_provider(&self) -> Option<Arc<dyn quorix_query::EmbeddingProvider>> {
        self.embedding_provider
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Configures the unified [`NeuralInferenceProvider`](quorix_search::NeuralInferenceProvider)
    /// backing neural ingest processors, `neural`/`neural_sparse` query rewriting, and `rerank` /
    /// `retrieval_augmented_generation` response processors.
    pub fn set_neural_provider(&self, provider: Arc<dyn quorix_search::NeuralInferenceProvider>) {
        *self
            .neural_provider
            .write()
            .unwrap_or_else(|p| p.into_inner()) = Some(provider);
    }

    /// Removes the explicitly configured [`NeuralInferenceProvider`](quorix_search::NeuralInferenceProvider).
    /// Operations requiring model inference will fail with HTTP 400 until a provider is set.
    pub fn clear_neural_provider(&self) {
        *self
            .neural_provider
            .write()
            .unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Returns the explicitly configured [`NeuralInferenceProvider`](quorix_search::NeuralInferenceProvider), if any.
    #[must_use]
    pub fn neural_provider(&self) -> Option<Arc<dyn quorix_search::NeuralInferenceProvider>> {
        self.neural_provider
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Returns the node's S3-FIFO resident k-NN graph cache & memory circuit breaker.
    #[must_use]
    pub fn knn_cache(&self) -> &Arc<quorix_index::KnnGraphCache> {
        &self.knn_cache
    }

    /// The phase times of the searches this node received.
    pub fn request_stats(&self) -> &crate::request_phases::RequestStats {
        &self.request_stats
    }

    /// Whether a search tells the time of its phases when the request does not say.
    pub(crate) fn default_phase_took(&self) -> bool {
        self.cluster_setting("search.phase_took_enabled").as_deref() == Some("true")
    }

    /// Makes this node answer the query and fetch steps of searches of other nodes.
    pub fn enable_search_steps(&self) {
        self.node_steps_enabled.store(true, Ordering::Release);
    }

    pub(crate) fn search_steps_enabled(&self) -> bool {
        self.node_steps_enabled.load(Ordering::Acquire)
    }

    /// Frees the search and SQL/PPL scan contexts whose keep-alive has passed.
    pub fn sweep_search_steps(&self) {
        let now = std::time::Instant::now();
        self.node_steps.sweep(now);
        self.remote_scroll_contexts.sweep(now);
        self.remote_pit_contexts.sweep(now);
        self.sql_scan_steps.sweep(now);
    }

    /// Returns the coordinator-held multi-cluster scroll context table.
    pub(crate) fn remote_scroll_contexts(
        &self,
    ) -> &crate::engine_state::Contexts<
        Arc<tokio::sync::Mutex<crate::remote_clusters::RemoteScrollState>>,
    > {
        &self.remote_scroll_contexts
    }

    /// Returns the number of open coordinator-held multi-cluster scroll buffers.
    #[must_use]
    pub fn remote_scroll_context_count(&self) -> usize {
        self.remote_scroll_contexts.len()
    }

    /// Returns the coordinator-held remote PIT owner record table.
    pub(crate) fn remote_pit_contexts(
        &self,
    ) -> &crate::engine_state::Contexts<crate::remote_clusters::RemotePitState> {
        &self.remote_pit_contexts
    }

    /// Returns the number of open coordinator-held remote PIT owner records.
    #[must_use]
    pub fn remote_pit_context_count(&self) -> usize {
        self.remote_pit_contexts.len()
    }

    /// How long the context of a query step waits for its fetch step.
    pub(crate) fn search_step_keep_alive(&self) -> std::time::Duration {
        let millis = self
            .cluster_setting("search.default_keep_alive")
            .and_then(|raw| parse_time_value_ms("search.default_keep_alive", &raw).ok())
            .filter(|&millis| millis > 0)
            .unwrap_or(300_000);
        std::time::Duration::from_millis(millis)
    }

    /// Returns the shared search snapshot context registry (PIT + Scroll).
    #[must_use]
    pub fn search_contexts(&self) -> &Arc<SnapshotContextRegistry> {
        &self.search_contexts
    }

    /// Returns the shared analyzer registry.
    #[must_use]
    pub fn analyzers(&self) -> &Arc<AnalyzerRegistry> {
        &self.analyzers
    }

    /// Returns a snapshot of the current persistent and transient cluster settings.
    #[must_use]
    pub fn cluster_settings(&self) -> ClusterSettings {
        self.cluster_settings
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Applies persistent and transient cluster setting updates (`None` deletes a key). An
    /// update that is refused leaves the settings as they are.
    pub fn update_cluster_settings(
        &self,
        persistent: &[(String, Option<String>)],
        transient: &[(String, Option<String>)],
    ) -> ClusterSettings {
        self.try_update_cluster_settings(persistent, transient)
            .unwrap_or_else(|_| self.cluster_settings())
    }

    /// Validates and applies persistent and transient cluster setting updates (`None` deletes a
    /// key); the settings that other components read are handed over to them.
    pub fn try_update_cluster_settings(
        &self,
        persistent: &[(String, Option<String>)],
        transient: &[(String, Option<String>)],
    ) -> QuorixResult<ClusterSettings> {
        self.apply_cluster_settings(persistent, transient)
    }

    /// Returns the live effective `indices.query.bool.max_clause_count` limit
    /// (`transient` > `persistent` > default `1024`).
    #[must_use]
    pub fn bool_max_clause_count(&self) -> usize {
        self.cluster_setting(BOOL_MAX_CLAUSE_COUNT_SETTING)
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(DEFAULT_BOOL_MAX_CLAUSE_COUNT)
    }

    /// Returns the live effective `search.max_buckets` limit
    /// (`transient` > `persistent` > default `65_535`).
    #[must_use]
    pub fn max_buckets(&self) -> u64 {
        self.cluster_setting(MAX_BUCKETS_SETTING)
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(DEFAULT_MAX_BUCKETS)
    }

    /// Whether searches may return the results of the shards that run when others fail, unless
    /// a request says otherwise (`search.default_allow_partial_results`, default `true`).
    #[must_use]
    pub fn default_allow_partial_results(&self) -> bool {
        self.cluster_setting(ALLOW_PARTIAL_RESULTS_SETTING)
            .as_deref()
            != Some("false")
    }

    /// Preloads `.qseg` Section 6 vector graphs for matching index(es) into the resident S3-FIFO
    /// k-NN graph cache. Returns `(total_shards, successful_shards, failed_shards)`.
    pub fn warmup_knn_indices(
        &self,
        index_expr: Option<&str>,
        sec: &SecurityContext,
    ) -> QuorixResult<(u64, u64, u64)> {
        let targets = self.resolve_indices(index_expr, false, true)?;
        let mut total = 0u64;
        let mut successful = 0u64;
        let clustered = self.cluster().is_clustered();
        for name in targets {
            let sec = self.index_security(sec, &name);
            let units = match self.shard_units(&name) {
                Ok(units) => units,
                Err(QuorixError::NoLocalCopy { .. }) if clustered => continue,
                Err(err) => return Err(err),
            };
            for shard in units {
                total += 1;
                let segments: Vec<(SegmentUlid, Arc<QsegSegmentReader>)> = {
                    let state = Self::lock(&shard);
                    state
                        .segments
                        .iter()
                        .map(|s| (s.ulid, Arc::clone(&s.reader)))
                        .collect()
                };
                for (ulid, reader) in segments {
                    let seg_id = ulid.to_string();
                    let start = Instant::now();
                    for (field, breakdown) in reader.vector_cache_entries(&sec) {
                        let key =
                            quorix_index::KnnCacheKey::new(name.as_str(), seg_id.as_str(), field);
                        let elapsed_ns =
                            start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
                        self.knn_cache.insert_or_touch(key, breakdown, elapsed_ns)?;
                    }
                }
                successful += 1;
            }
        }
        Ok((total, successful, 0))
    }

    /// Merges live open Section 6 vector memory bytes across all local shards into `stats`
    /// without double-counting entries already tracked in `knn_cache`.
    pub(crate) fn merge_live_vector_stats(&self, stats: &mut quorix_index::KnnCacheStats) {
        let sec = SecurityContext::unrestricted();
        let names: Vec<String> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .keys()
            .cloned()
            .collect();
        let mut live_graph = 0u64;
        let mut live_code = 0u64;
        let mut live_soa = 0u64;
        let mut live_count = 0u64;
        let mut by_index: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        for name in names {
            let Ok(units) = self.shard_units(&name) else {
                continue;
            };
            for shard in units {
                let segments: Vec<Arc<QsegSegmentReader>> = {
                    let state = Self::lock(&shard);
                    state
                        .segments
                        .iter()
                        .map(|s| Arc::clone(&s.reader))
                        .collect()
                };
                for reader in segments {
                    for (_field, b) in reader.vector_cache_entries(&sec) {
                        let total = b.total_bytes();
                        live_graph = live_graph.saturating_add(b.graph_bytes);
                        live_code = live_code.saturating_add(b.rabitq_code_bytes);
                        live_soa = live_soa.saturating_add(b.soa_factor_bytes);
                        live_count = live_count.saturating_add(1);
                        let entry = by_index.entry(name.clone()).or_insert((0, 0));
                        entry.0 = entry.0.saturating_add(total);
                        entry.1 = entry.1.saturating_add(1);
                    }
                }
            }
        }
        let live_total = live_graph
            .saturating_add(live_code)
            .saturating_add(live_soa);
        if live_total > stats.graph_memory_usage_bytes {
            stats.graph_memory_usage_bytes = live_total;
            stats.hnsw_graph_bytes = live_graph;
            stats.rabitq_code_bytes = live_code;
            stats.soa_factor_bytes = live_soa;
            stats.entry_count = stats.entry_count.max(live_count);
            if stats.graph_memory_limit_bytes > 0 {
                stats.graph_memory_usage_percentage = (stats.graph_memory_usage_bytes as f64
                    / stats.graph_memory_limit_bytes as f64
                    * 100.0)
                    .min(100.0);
            }
        }
        for (idx, (bytes, count)) in by_index {
            let entry =
                stats
                    .indices_in_cache
                    .entry(idx)
                    .or_insert(quorix_index::KnnIndexCacheStats {
                        graph_memory_usage_bytes: 0,
                        graph_memory_usage_percentage: 0.0,
                        graph_count: 0,
                    });
            if bytes > entry.graph_memory_usage_bytes {
                entry.graph_memory_usage_bytes = bytes;
                entry.graph_count = count;
                if stats.graph_memory_limit_bytes > 0 {
                    entry.graph_memory_usage_percentage =
                        (bytes as f64 / stats.graph_memory_limit_bytes as f64 * 100.0).min(100.0);
                }
            }
        }
    }

    /// Evicts unpinned cached k-NN graph entries for matching index(es).
    /// Returns `(total_shards, successful_shards, failed_shards)`.
    pub fn clear_knn_cache(&self, index_expr: Option<&str>) -> QuorixResult<(u64, u64, u64)> {
        let targets = self.resolve_indices(index_expr, false, true)?;
        let view = self
            .cluster()
            .is_clustered()
            .then(|| crate::cluster_view::ClusterView::of(self));
        let mut total = 0u64;
        for name in targets {
            if let Some(view) = &view
                && !view.holds_copy(&name)
            {
                continue;
            }
            total += 1;
            let _ = self.knn_cache.clear_index(&name);
        }
        Ok((total, total, 0))
    }

    /// Registers a trained k-NN model record.
    pub fn register_knn_model(
        &self,
        model: crate::engine_state::KnnModelRecord,
    ) -> QuorixResult<()> {
        let state = self.store.current_state();
        if state
            .custom_value(crate::durable_state::KIND_KNN_MODEL, &model.model_id)
            .is_some()
        {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "knn_model".to_owned(),
                resource_id: model.model_id,
                index_uuid: None,
                reason: "model id already exists".to_owned(),
            });
        }
        self.persist_custom(
            crate::durable_state::KIND_KNN_MODEL,
            &model.model_id,
            crate::state_follow::knn_model_to_json(&model),
        )
    }

    /// Retrieves a registered k-NN model by ID.
    pub fn get_knn_model(
        &self,
        model_id: &str,
    ) -> QuorixResult<crate::engine_state::KnnModelRecord> {
        if let Some((_, err)) = self
            .unreadable_knn_models
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(model_id)
        {
            return Err(QuorixError::StorageCorruption {
                reason: format!("k-NN model [{model_id}] cannot be read by this version: {err}"),
                caused_by: None,
            });
        }
        let models = self.knn_models.read().unwrap_or_else(|p| p.into_inner());
        models
            .get(model_id)
            .cloned()
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "knn_model".to_owned(),
                resource_id: model_id.to_owned(),
                reason: format!("Model [{model_id}] not found"),
            })
    }

    /// Deletes a registered k-NN model by ID.
    pub fn delete_knn_model(&self, model_id: &str) -> QuorixResult<()> {
        let state = self.store.current_state();
        if state
            .custom_value(crate::durable_state::KIND_KNN_MODEL, model_id)
            .is_none()
        {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "knn_model".to_owned(),
                resource_id: model_id.to_owned(),
                reason: format!("Model [{model_id}] not found"),
            });
        }
        self.remove_custom(crate::durable_state::KIND_KNN_MODEL, model_id)
    }

    /// Lists all registered k-NN models in deterministic ID order.
    #[must_use]
    pub fn list_knn_models(&self) -> Vec<crate::engine_state::KnnModelRecord> {
        self.knn_models
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .cloned()
            .collect()
    }

    /// Returns the shared S3-FIFO compiled script cache and compilation rate limiter.
    #[must_use]
    pub fn script_cache(&self) -> &Arc<quorix_search::quorix_painless::ScriptCache> {
        &self.script_cache
    }

    /// Durably stores and then inserts or replaces a stored script definition.
    pub fn put_stored_script(
        &self,
        record: crate::engine_state::StoredScriptRecord,
    ) -> QuorixResult<()> {
        let json = crate::durable_state::stored_script_to_json(&record);
        self.persist_custom(crate::durable_state::KIND_STORED_SCRIPT, &record.id, json)
    }

    /// Returns a stored script by ID, if present.
    #[must_use]
    pub fn get_stored_script(&self, id: &str) -> Option<crate::engine_state::StoredScriptRecord> {
        self.stored_scripts
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(id)
            .cloned()
    }

    /// Deletes a stored script by ID durably, returning `true` when it existed.
    pub fn delete_stored_script(&self, id: &str) -> QuorixResult<bool> {
        let exists = self
            .store
            .current_state()
            .custom_value(crate::durable_state::KIND_STORED_SCRIPT, id)
            .is_some();
        if !exists {
            return Ok(false);
        }
        self.remove_custom(crate::durable_state::KIND_STORED_SCRIPT, id)?;
        Ok(true)
    }

    /// Durably stores and then inserts or replaces a validated search pipeline definition.
    pub fn put_search_pipeline(
        &self,
        def: quorix_search::SearchPipelineDefinition,
    ) -> QuorixResult<()> {
        self.persist_custom(
            crate::durable_state::KIND_SEARCH_PIPELINE,
            &def.id,
            def.definition_json.clone(),
        )
    }

    /// Returns a registered search pipeline by ID, if present.
    #[must_use]
    pub fn get_search_pipeline(
        &self,
        id: &str,
    ) -> Option<Arc<quorix_search::SearchPipelineDefinition>> {
        self.search_pipelines
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(id)
            .cloned()
    }

    /// Returns a stored script by ID, failing if the stored definition cannot be read by this
    /// version.
    pub fn try_get_stored_script(
        &self,
        id: &str,
    ) -> QuorixResult<Option<crate::engine_state::StoredScriptRecord>> {
        if let Some((_, err)) = self
            .unreadable_stored_scripts
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(id)
        {
            return Err(QuorixError::StorageCorruption {
                reason: format!("stored script [{id}] cannot be read by this version: {err}"),
                caused_by: None,
            });
        }
        Ok(self.get_stored_script(id))
    }

    /// Returns a search pipeline by ID, failing if the stored definition cannot be read by this
    /// version.
    pub fn try_get_search_pipeline(
        &self,
        id: &str,
    ) -> QuorixResult<Option<Arc<quorix_search::SearchPipelineDefinition>>> {
        if let Some((_, err)) = self
            .unreadable_search_pipelines
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(id)
        {
            return Err(QuorixError::StorageCorruption {
                reason: format!("search pipeline [{id}] cannot be read by this version: {err}"),
                caused_by: None,
            });
        }
        Ok(self.get_search_pipeline(id))
    }

    /// Lists `(id, raw_json)` pairs of search pipelines kept raw because this version cannot parse
    /// them.
    #[must_use]
    pub fn list_unreadable_search_pipelines(&self) -> Vec<(String, String)> {
        self.unreadable_search_pipelines
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|(id, (raw, _))| (id.clone(), raw.clone()))
            .collect()
    }

    /// Returns the parse error for a snapshot repository that was kept raw because this version
    /// could not register it.
    #[must_use]
    pub fn unreadable_snapshot_repo_error(&self, name: &str) -> Option<String> {
        self.unreadable_snapshot_repos
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(name)
            .map(|(_, err)| err.clone())
    }

    /// Lists all registered search pipelines in deterministic ID order.
    #[must_use]
    pub fn list_search_pipelines(&self) -> Vec<Arc<quorix_search::SearchPipelineDefinition>> {
        self.search_pipelines
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .cloned()
            .collect()
    }

    /// Deletes a search pipeline by ID or pattern, returning `404 resource_not_found_exception` if absent.
    /// The lone `*` may find nothing, as in OpenSearch.
    pub fn delete_search_pipeline(&self, id: &str) -> QuorixResult<()> {
        let kind = crate::durable_state::KIND_SEARCH_PIPELINE;
        let found: Vec<String> = self
            .store
            .current_state()
            .custom_entries(kind)
            .into_iter()
            .filter(|(name, _)| wildcard_match(id, name))
            .map(|(name, _)| name.to_owned())
            .collect();
        if found.is_empty() && id != "*" {
            return Err(QuorixError::ResourceNotFound {
                resource_type: String::new(),
                resource_id: id.to_owned(),
                reason: format!("pipeline [{id}] is missing"),
            });
        }
        found
            .iter()
            .try_for_each(|name| self.remove_custom(kind, name))
    }

    /// Resolves `index.search.default_pipeline` from the target indices (returns the first
    /// configured value across `targets`).
    #[must_use]
    pub fn resolve_default_search_pipeline(&self, targets: &[String]) -> Option<String> {
        let state = self.store.current_state();
        for name in targets {
            let Some(meta) = state.index_by_name(name) else {
                continue;
            };
            let extra = &meta.settings.extra;
            if let Some(p) = extra
                .get("index.search.default_pipeline")
                .or_else(|| extra.get("search.default_pipeline"))
            {
                let trimmed = p.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }
        None
    }
}
