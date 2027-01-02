use super::*;

/// Synchronous metadata-store boundary used by [`SingleNodeEngine`].
///
/// Production single-node runs wrap [`LocalWalMetadataStore`], while multi-node tests can inject
/// an Raft-backed adapter that commits through OpenRaft while exposing the same synchronous
/// delta API to the engine's write paths.
pub trait SyncMetadataStore: MetadataStore {
    /// Synchronously validates, commits, and returns the deterministic apply outcome.
    fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome>;

    /// Synchronously commits `delta` only when this node leads, refusing instead of forwarding a
    /// full-document snapshot to another leader. Single-node stores delegate to
    /// [`Self::apply_delta_sync`].
    fn apply_delta_sync_local_leader(
        &self,
        delta: ClusterStateDelta,
    ) -> QuorixResult<ApplyOutcome> {
        self.apply_delta_sync(delta)
    }

    /// Like [`Self::apply_delta_sync_local_leader`], refusing before append if the committed
    /// leader `(term, node_id)` no longer matches `expected_leader`.
    fn apply_delta_sync_local_leader_with_stamp(
        &self,
        delta: ClusterStateDelta,
        _expected_leader: Option<quorix_common::LeaderStamp>,
    ) -> QuorixResult<ApplyOutcome> {
        self.apply_delta_sync_local_leader(delta)
    }

    /// Like [`Self::apply_delta_sync_local_leader_with_stamp`], capping the wait to `deadline`
    /// when provided.
    fn apply_delta_sync_local_leader_with_stamp_until(
        &self,
        delta: ClusterStateDelta,
        expected_leader: Option<quorix_common::LeaderStamp>,
        _deadline: Option<std::time::Instant>,
    ) -> QuorixResult<ApplyOutcome> {
        self.apply_delta_sync_local_leader_with_stamp(delta, expected_leader)
    }

    /// Waits until this leader has applied every entry committed by prior terms; returns
    /// [`QuorixError::NotLeader`] if this node does not lead.
    fn wait_caught_up(&self) -> QuorixResult<()> {
        Ok(())
    }

    /// Like [`Self::wait_caught_up`], returning the committed leader stamp from the same
    /// metrics snapshot when backed by Raft.
    fn wait_caught_up_stamp(&self) -> QuorixResult<Option<quorix_common::LeaderStamp>> {
        self.wait_caught_up().map(|()| None)
    }

    /// Like [`Self::wait_caught_up_stamp`], capping the wait to `deadline` when provided.
    fn wait_caught_up_stamp_until(
        &self,
        _deadline: Option<std::time::Instant>,
    ) -> QuorixResult<Option<quorix_common::LeaderStamp>> {
        self.wait_caught_up_stamp()
    }

    /// Commits a leader-only barrier entry so any earlier entry whose outcome was unknown is
    /// settled (applied or discarded) before another write proceeds.
    fn leader_fence(&self) -> QuorixResult<()> {
        Ok(())
    }

    /// Like [`Self::leader_fence`], capping the wait to `deadline` when provided.
    fn leader_fence_until(&self, _deadline: Option<std::time::Instant>) -> QuorixResult<()> {
        self.leader_fence()
    }

    /// Atomically rewrites matching `PutCustom` records in a local metadata WAL file.
    /// Non-local stores return `Ok(0)`.
    fn scrub_custom_records(
        &self,
        _target_kind: &str,
        _target_id: &str,
        _transform: &mut dyn FnMut(&str) -> Option<String>,
    ) -> QuorixResult<usize> {
        Ok(0)
    }
}

impl SyncMetadataStore for LocalWalMetadataStore {
    fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
        LocalWalMetadataStore::apply_delta_sync(self, delta)
    }

    fn scrub_custom_records(
        &self,
        target_kind: &str,
        target_id: &str,
        transform: &mut dyn FnMut(&str) -> Option<String>,
    ) -> QuorixResult<usize> {
        LocalWalMetadataStore::scrub_custom_records(self, target_kind, target_id, transform)
    }
}

/// Type-erased synchronous metadata store held by [`SingleNodeEngine`].
pub struct EngineMetadataStore {
    pub(super) inner: Arc<dyn SyncMetadataStore>,
}

impl std::fmt::Debug for EngineMetadataStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineMetadataStore")
            .field("state_version", &self.current_state().state_version)
            .finish()
    }
}

impl EngineMetadataStore {
    /// Wraps a caller-supplied synchronous metadata store implementation.
    #[must_use]
    pub fn from_sync(inner: Arc<dyn SyncMetadataStore>) -> Arc<Self> {
        Arc::new(Self { inner })
    }

    /// Wraps a local WAL metadata store.
    #[must_use]
    pub fn from_local(store: Arc<LocalWalMetadataStore>) -> Arc<Self> {
        Self::from_sync(store)
    }

    /// Returns the latest committed cluster-state snapshot.
    #[must_use]
    pub fn current_state(&self) -> Arc<ClusterState> {
        self.inner.current_state()
    }

    /// Applies a metadata delta synchronously.
    pub fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
        self.inner.apply_delta_sync(delta)
    }

    /// Applies a metadata delta synchronously only when this node leads.
    pub fn apply_delta_sync_local_leader(
        &self,
        delta: ClusterStateDelta,
    ) -> QuorixResult<ApplyOutcome> {
        self.inner.apply_delta_sync_local_leader(delta)
    }

    /// Applies a metadata delta synchronously only when `expected_leader` still matches.
    pub fn apply_delta_sync_local_leader_with_stamp(
        &self,
        delta: ClusterStateDelta,
        expected_leader: Option<quorix_common::LeaderStamp>,
    ) -> QuorixResult<ApplyOutcome> {
        self.inner
            .apply_delta_sync_local_leader_with_stamp(delta, expected_leader)
    }

    /// Applies a metadata delta synchronously only when `expected_leader` still matches, capped
    /// to `deadline` when provided.
    pub fn apply_delta_sync_local_leader_with_stamp_until(
        &self,
        delta: ClusterStateDelta,
        expected_leader: Option<quorix_common::LeaderStamp>,
        deadline: Option<std::time::Instant>,
    ) -> QuorixResult<ApplyOutcome> {
        self.inner
            .apply_delta_sync_local_leader_with_stamp_until(delta, expected_leader, deadline)
    }

    /// Waits until this leader has applied every entry committed by prior terms.
    pub fn wait_caught_up(&self) -> QuorixResult<()> {
        self.inner.wait_caught_up()
    }

    /// Waits until this leader has applied every entry committed by prior terms and returns its
    /// committed leader stamp when backed by Raft.
    pub fn wait_caught_up_stamp(&self) -> QuorixResult<Option<quorix_common::LeaderStamp>> {
        self.inner.wait_caught_up_stamp()
    }

    /// Like [`Self::wait_caught_up_stamp`], capped to `deadline` when provided.
    pub fn wait_caught_up_stamp_until(
        &self,
        deadline: Option<std::time::Instant>,
    ) -> QuorixResult<Option<quorix_common::LeaderStamp>> {
        self.inner.wait_caught_up_stamp_until(deadline)
    }

    /// Commits a leader-only barrier entry to settle an unknown commit outcome.
    pub fn leader_fence(&self) -> QuorixResult<()> {
        self.inner.leader_fence()
    }

    /// Like [`Self::leader_fence`], capped to `deadline` when provided.
    pub fn leader_fence_until(&self, deadline: Option<std::time::Instant>) -> QuorixResult<()> {
        self.inner.leader_fence_until(deadline)
    }

    /// Atomically scrubs matching `PutCustom` records in a local metadata WAL file.
    pub fn scrub_custom_records(
        &self,
        target_kind: &str,
        target_id: &str,
        transform: &mut dyn FnMut(&str) -> Option<String>,
    ) -> QuorixResult<usize> {
        self.inner
            .scrub_custom_records(target_kind, target_id, transform)
    }
}

impl MetadataStore for EngineMetadataStore {
    fn current_state(&self) -> Arc<ClusterState> {
        self.inner.current_state()
    }

    fn last_leader_contact_ms(&self) -> u64 {
        self.inner.last_leader_contact_ms()
    }

    fn is_caught_up(&self) -> bool {
        self.inner.is_caught_up()
    }

    fn wait_for_security_epoch(
        &self,
        epoch: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        self.inner.wait_for_security_epoch(epoch, timeout)
    }

    fn apply_delta(&self, delta: ClusterStateDelta) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
        self.inner.apply_delta(delta)
    }

    fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
        self.inner.subscribe()
    }

    fn wait_for_state_version(
        &self,
        version: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        self.inner.wait_for_state_version(version, timeout)
    }
}

impl SingleNodeEngine {
    /// The cluster this node belongs to.
    #[must_use]
    pub fn cluster(&self) -> Arc<dyn crate::cluster_service::ClusterService> {
        Arc::clone(&self.cluster.read().unwrap_or_else(|p| p.into_inner()))
    }

    /// Binds the local-node observer hook once at node startup.
    pub fn bind_local_node_hook(&self, hook: Arc<dyn crate::engine_hooks::LocalNodeHook>) {
        self.hooks.set_local_node(hook);
    }

    /// Binds the bulk reroute access hook once at node startup.
    pub fn bind_bulk_access_hook(&self, hook: Arc<dyn crate::engine_hooks::BulkAccessHook>) {
        self.hooks.set_bulk_access(hook);
    }

    /// Binds the search-pipeline settings extractor hook once at node startup.
    pub fn bind_search_pipeline_settings_hook(
        &self,
        hook: Arc<dyn crate::engine_hooks::SearchPipelineSettingsHook>,
    ) {
        self.hooks.set_search_pipeline(hook);
    }

    /// Binds the k-NN index settings extractor/validator hook once at node startup.
    pub fn bind_knn_settings_hook(&self, hook: Arc<dyn crate::engine_hooks::KnnSettingsHook>) {
        self.hooks.set_knn_settings(hook);
    }

    /// Binds the semantic mapping and query rewrite hook once at node startup.
    pub fn bind_semantic_hook(&self, hook: Arc<dyn crate::engine_hooks::SemanticHook>) {
        self.hooks.set_semantic(hook);
    }

    /// Binds the ingest pipeline and semantic write hook once at node startup.
    pub fn bind_ingest_write_hook(&self, hook: Arc<dyn crate::engine_hooks::IngestWriteHook>) {
        self.hooks.set_ingest_write(hook);
    }

    /// Installs the primary shard stats hook used for rollover checks.
    pub fn bind_primary_stats_hook(&self, hook: Arc<dyn crate::engine_hooks::PrimaryStatsHook>) {
        self.hooks.set_primary_stats(hook);
    }

    /// Verifies that all required upward hooks were bound at node startup.
    pub fn verify_engine_hooks(&self) -> QuorixResult<()> {
        self.hooks.verify_all()
    }

    /// Connects the engine to its cluster. Called once at start, before the node serves requests.
    pub fn set_cluster(&self, cluster: Arc<dyn crate::cluster_service::ClusterService>) {
        *self.cluster.write().unwrap_or_else(|p| p.into_inner()) = cluster;
        self.hooks.local_node().on_local_node(&self.local_node());
    }

    /// This node as the cluster state describes it.
    #[must_use]
    pub fn local_node(&self) -> Arc<quorix_common::ClusterNode> {
        let id = self.cluster().local_node_id();
        self.store
            .current_state()
            .node(&id)
            .cloned()
            .unwrap_or_else(|| crate::cluster_service::unknown_node(id))
    }

    /// Returns the backing cluster metadata store.
    #[must_use]
    pub fn metadata_store(&self) -> &Arc<EngineMetadataStore> {
        &self.store
    }

    /// Returns the backing metadata store (used by ingest & admin handlers).
    #[must_use]
    pub(crate) const fn store(&self) -> &Arc<EngineMetadataStore> {
        &self.store
    }

    /// Synchronizes every resident shard's metadata, field registry, and segment sink with the
    /// latest committed cluster metadata state (used by replica nodes after Raft commits).
    pub fn sync_all_metadata(&self) -> QuorixResult<()> {
        let shards: Vec<Arc<IndexShard>> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
            .cloned()
            .collect();
        for shard in shards {
            let mut state = Self::lock(&shard);
            self.sync_metadata(&shard, &mut state)?;
        }
        Ok(())
    }

    /// Builds an empty local shard for every index present in the committed metadata state that
    /// this engine has not yet hydrated (multi-node replica/index bootstrap helper).
    pub fn hydrate_indices_from_metadata(&self) -> QuorixResult<usize> {
        let state = self.store.current_state();
        let missing: Vec<(String, IndexUuid)> = state
            .indices
            .iter()
            .filter(|(_, meta)| !self.exists_index(&meta.name))
            .map(|(uuid, meta)| (meta.name.clone(), *uuid))
            .collect();
        let mut hydrated = 0usize;
        for (name, uuid) in missing {
            self.restore_index_from_disk(&name, uuid, Vec::new())?;
            hydrated += 1;
        }
        if hydrated > 0 {
            self.sync_all_metadata()?;
        }
        Ok(hydrated)
    }
}
