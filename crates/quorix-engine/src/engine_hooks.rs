//! Narrow upward hooks letting `SingleNodeEngine` invoke handler-layer behavior without
//! importing handler modules directly.
//!
//! Each hook is installed once when the node is built and verified before serving requests.
//! Normal `_bulk` and `_search` requests without pipelines, semantic fields, or neural queries
//! do not call through these traits.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use quorix_common::{
    ClusterNode, ClusterState, IndexMapping, QuorixError, QuorixResult, SecurityContext,
};
use quorix_query::Query;

use crate::engine::{ClusterSettings, SingleNodeEngine, WriteOptions};

/// Listener notified when the engine's cluster handle is attached.
pub trait LocalNodeHook: Send + Sync {
    /// Records the node descriptor of this process.
    fn on_local_node(&self, node: &Arc<ClusterNode>);
}

/// Permission check invoked when an ingest pipeline reroutes a bulk item to another index.
pub trait BulkAccessHook: Send + Sync {
    /// Checks whether `sec` may index into `index` (including index creation if missing).
    fn check_bulk_index(
        &self,
        engine: &SingleNodeEngine,
        sec: &SecurityContext,
        index: &str,
    ) -> QuorixResult<()>;
}

/// Extracts search-pipeline settings from create-index and restore bodies.
pub trait SearchPipelineSettingsHook: Send + Sync {
    /// Extracts `index.search.default_pipeline` into `extra`.
    fn extract_settings(&self, body: &[u8], extra: &mut BTreeMap<String, String>);
}

/// Extracts and validates `index.knn*` settings during index creation, restore, and updates.
pub trait KnnSettingsHook: Send + Sync {
    /// Extracts and validates `index.knn*` settings from `body` into `extra`.
    fn extract_index_settings(
        &self,
        body: &[u8],
        extra: &mut BTreeMap<String, String>,
    ) -> QuorixResult<()>;

    /// Validates one `index.knn*` setting update (key without the leading `"index."` prefix).
    fn validate_index_setting(&self, short_key: &str, value: &str) -> QuorixResult<()>;
}

/// Semantic mapping transformation and neural query rewriting hooks.
pub trait SemanticHook: Send + Sync {
    /// Transforms `semantic` field definitions in a create-index or put-mapping JSON body.
    fn transform_mapping(
        &self,
        engine: &SingleNodeEngine,
        index_name: &str,
        body: &[u8],
        cluster_settings: &ClusterSettings,
        cluster_state: Option<&ClusterState>,
        is_create_index: bool,
    ) -> QuorixResult<Option<Vec<u8>>>;

    /// Returns `true` when `query` needs an embedding model for `mapping`.
    fn query_needs_model_for_mapping(&self, query: &Query, mapping: &IndexMapping) -> bool;

    /// Returns `true` when `query` needs a dense embedding provider for `mapping`.
    fn query_needs_dense_embedding_for_mapping(
        &self,
        query: &Query,
        mapping: &IndexMapping,
    ) -> bool;

    /// Returns the first model id referenced by a neural clause in `query`.
    fn first_neural_model_id(
        &self,
        query: &Query,
        mapping: Option<&IndexMapping>,
    ) -> Option<String>;

    /// Rewrites semantic `neural` clauses for `mapping`, returning `(query, text_embeddings)`.
    fn rewrite_semantic_neural(
        &self,
        engine: &SingleNodeEngine,
        query: &Query,
        mapping: &IndexMapping,
    ) -> QuorixResult<(Query, usize)>;
}

/// Input document for [`IngestWriteHook::execute_single`].
pub struct SingleIngestInput<'a> {
    /// Cluster state snapshot used to resolve pipelines and target mappings.
    pub state: &'a ClusterState,
    /// Target index or alias name.
    pub index: &'a str,
    /// Optional document id.
    pub id: Option<&'a str>,
    /// Optional routing value.
    pub routing: Option<&'a str>,
    /// Raw JSON `_source` bytes.
    pub source: &'a [u8],
    /// Initial (request or default) ingest pipeline id.
    pub initial_pipeline: Option<&'a str>,
    /// Final ingest pipeline id.
    pub final_pipeline: Option<&'a str>,
    /// When set, seeds write options before execution and returns patched options if changed.
    pub seed_opts: Option<&'a WriteOptions>,
    /// Whether to apply automatic semantic field enrichment after user pipelines.
    pub apply_semantic: bool,
    /// Fixed concrete target index for semantic enrichment (data stream backing writes).
    pub fixed_semantic_index: Option<&'a str>,
    /// Optional caller security context bound for ML access checks.
    pub caller: Option<&'a SecurityContext>,
}

/// Output document from [`IngestWriteHook::execute_single`].
pub struct SingleIngestOutput {
    /// Resulting index name (may have been rewritten by a pipeline).
    pub index: String,
    /// Resulting document id.
    pub id: Option<String>,
    /// Resulting routing value.
    pub routing: Option<String>,
    /// Resulting JSON `_source` bytes.
    pub source: Vec<u8>,
    /// Whether a processor dropped the document.
    pub dropped: bool,
    /// Updated write options when a processor changed concurrency or routing fields.
    pub patched_opts: Option<WriteOptions>,
}

/// One item in a batch passed to [`IngestWriteHook::execute_batch`].
pub struct BatchIngestItem<'a> {
    /// Target index or alias name.
    pub index: &'a str,
    /// Optional document id.
    pub id: Option<&'a str>,
    /// Optional routing value.
    pub routing: Option<&'a str>,
    /// Raw JSON `_source` bytes.
    pub source: &'a [u8],
}

/// Input for [`IngestWriteHook::apply_update`].
pub struct UpdateIngestInput<'a> {
    /// Cluster state snapshot used to resolve pipelines when `pipelines` is `Some`.
    pub state: Option<&'a ClusterState>,
    /// Target shard index mapping.
    pub mapping: &'a IndexMapping,
    /// Concrete index name.
    pub index: &'a str,
    /// Document id.
    pub id: &'a str,
    /// Effective routing value.
    pub routing: Option<&'a str>,
    /// Candidate JSON `_source` bytes.
    pub source: &'a [u8],
    /// Optional `(initial, final)` user ingest pipelines to run before semantic enrichment.
    pub pipelines: Option<(Option<&'a str>, Option<&'a str>)>,
    /// Optional previous document JSON `_source` bytes for `skip_existing_embedding`.
    pub prev_source: Option<&'a [u8]>,
    /// Optional caller security context bound for ML access checks.
    pub caller: Option<&'a SecurityContext>,
}

/// Output of [`IngestWriteHook::apply_update`].
pub enum UpdateIngestOutput {
    /// A user ingest processor dropped the document.
    Dropped,
    /// Pipelines and/or semantic enrichment finished.
    Applied {
        /// Rewritten JSON `_source` bytes when modified, `None` when unchanged.
        source: Option<Vec<u8>>,
    },
}

/// Ingest pipeline execution, semantic field enrichment, and ML caller scoping hook.
pub trait IngestWriteHook: Send + Sync {
    /// Extracts `index.default_pipeline` and `index.final_pipeline` from `body` into `extra`.
    fn extract_pipeline_settings(&self, body: &[u8], extra: &mut BTreeMap<String, String>);

    /// Runs ingest pipelines (and optional semantic field enrichment) for one document.
    fn execute_single(
        &self,
        engine: &SingleNodeEngine,
        input: SingleIngestInput<'_>,
    ) -> QuorixResult<SingleIngestOutput>;

    /// Runs one grouped batch sharing `(initial_pipeline, final_pipeline)` with coalesced
    /// neural pipeline and semantic field calls.
    fn execute_batch(
        &self,
        engine: &SingleNodeEngine,
        state: &ClusterState,
        initial_pipeline: Option<&str>,
        final_pipeline: Option<&str>,
        items: &[BatchIngestItem<'_>],
        caller: Option<&SecurityContext>,
    ) -> QuorixResult<Vec<QuorixResult<SingleIngestOutput>>>;

    /// Runs optional user ingest pipelines and semantic field enrichment for an `_update` write.
    fn apply_update(
        &self,
        engine: &SingleNodeEngine,
        input: UpdateIngestInput<'_>,
        before_model: &mut dyn FnMut() -> QuorixResult<()>,
    ) -> QuorixResult<UpdateIngestOutput>;
}

/// Fetches primary shard docs/store stats across cluster nodes for rollover evaluation.
pub trait PrimaryStatsHook: Send + Sync {
    /// Queries `(docs, total_primary_bytes, max_primary_shard_bytes)` within `timeout`.
    fn primary_shard_stats_with_timeout(
        &self,
        engine: &SingleNodeEngine,
        index: &str,
        expected_shards: u32,
        timeout: std::time::Duration,
    ) -> Result<(u64, u64, u64), crate::engine_state::PrimaryStatsError>;
}

/// Manages handler-owned per-engine search/scan/remote context tables keyed by engine instance id.
pub trait NodeContextsHook: Send + Sync {
    /// Sweeps expired search steps, SQL scan cursors, and remote scroll/PIT contexts for `engine_id`.
    fn sweep_contexts(&self, engine_id: u64, now: std::time::Instant);
    /// Returns the number of open multi-cluster scroll contexts for `engine_id`.
    fn remote_scroll_context_count(&self, engine_id: u64) -> usize;
    /// Returns the number of open remote PIT contexts for `engine_id`.
    fn remote_pit_context_count(&self, engine_id: u64) -> usize;
}

/// Narrow helper hook for LTR `sltr` query resolution.
pub trait EngineSupportHook: Send + Sync {
    /// Builds the request-scoped `sltr` resolver for query validation.
    fn sltr_resolver(
        &self,
        engine: &SingleNodeEngine,
        sec: &SecurityContext,
    ) -> Option<Arc<dyn quorix_query::sltr::SltrResolver>>;
}

/// Once-bound upward hooks held by [`SingleNodeEngine`].
#[derive(Default)]
pub(crate) struct EngineHooks {
    local_node: OnceLock<Arc<dyn LocalNodeHook>>,
    bulk_access: OnceLock<Arc<dyn BulkAccessHook>>,
    search_pipeline: OnceLock<Arc<dyn SearchPipelineSettingsHook>>,
    knn_settings: OnceLock<Arc<dyn KnnSettingsHook>>,
    semantic: OnceLock<Arc<dyn SemanticHook>>,
    ingest_write: OnceLock<Arc<dyn IngestWriteHook>>,
    primary_stats: OnceLock<Arc<dyn PrimaryStatsHook>>,
    node_contexts: OnceLock<Arc<dyn NodeContextsHook>>,
    support: OnceLock<Arc<dyn EngineSupportHook>>,
}

impl EngineHooks {
    pub(crate) fn set_local_node(&self, hook: Arc<dyn LocalNodeHook>) {
        let _ = self.local_node.set(hook);
    }

    pub(crate) fn set_bulk_access(&self, hook: Arc<dyn BulkAccessHook>) {
        let _ = self.bulk_access.set(hook);
    }

    pub(crate) fn set_search_pipeline(&self, hook: Arc<dyn SearchPipelineSettingsHook>) {
        let _ = self.search_pipeline.set(hook);
    }

    pub(crate) fn set_knn_settings(&self, hook: Arc<dyn KnnSettingsHook>) {
        let _ = self.knn_settings.set(hook);
    }

    pub(crate) fn set_semantic(&self, hook: Arc<dyn SemanticHook>) {
        let _ = self.semantic.set(hook);
    }

    pub(crate) fn set_ingest_write(&self, hook: Arc<dyn IngestWriteHook>) {
        let _ = self.ingest_write.set(hook);
    }

    pub(crate) fn set_primary_stats(&self, hook: Arc<dyn PrimaryStatsHook>) {
        let _ = self.primary_stats.set(hook);
    }

    pub(crate) fn set_node_contexts(&self, hook: Arc<dyn NodeContextsHook>) {
        let _ = self.node_contexts.set(hook);
    }

    pub(crate) fn set_support(&self, hook: Arc<dyn EngineSupportHook>) {
        let _ = self.support.set(hook);
    }

    pub(crate) fn local_node(&self) -> &dyn LocalNodeHook {
        self.local_node
            .get()
            .expect("LocalNodeHook must be bound when the node starts")
            .as_ref()
    }

    pub(crate) fn bulk_access(&self) -> &dyn BulkAccessHook {
        self.bulk_access
            .get()
            .expect("BulkAccessHook must be bound when the node starts")
            .as_ref()
    }

    pub(crate) fn search_pipeline(&self) -> &dyn SearchPipelineSettingsHook {
        self.search_pipeline
            .get()
            .expect("SearchPipelineSettingsHook must be bound when the node starts")
            .as_ref()
    }

    pub(crate) fn knn_settings(&self) -> &dyn KnnSettingsHook {
        self.knn_settings
            .get()
            .expect("KnnSettingsHook must be bound when the node starts")
            .as_ref()
    }

    pub(crate) fn semantic(&self) -> &dyn SemanticHook {
        self.semantic
            .get()
            .expect("SemanticHook must be bound when the node starts")
            .as_ref()
    }

    pub(crate) fn ingest_write(&self) -> &dyn IngestWriteHook {
        self.ingest_write
            .get()
            .expect("IngestWriteHook must be bound when the node starts")
            .as_ref()
    }

    pub(crate) fn primary_stats(&self) -> &dyn PrimaryStatsHook {
        self.primary_stats
            .get()
            .expect("PrimaryStatsHook must be bound when the node starts")
            .as_ref()
    }

    pub(crate) fn node_contexts(&self) -> &dyn NodeContextsHook {
        self.node_contexts
            .get()
            .expect("NodeContextsHook must be bound when the node starts")
            .as_ref()
    }

    pub(crate) fn support(&self) -> &dyn EngineSupportHook {
        self.support
            .get()
            .expect("EngineSupportHook must be bound when the node starts")
            .as_ref()
    }

    /// Returns an error if any required hook was not bound at startup.
    pub(crate) fn verify_all(&self) -> QuorixResult<()> {
        let missing = if self.local_node.get().is_none() {
            Some("LocalNodeHook")
        } else if self.bulk_access.get().is_none() {
            Some("BulkAccessHook")
        } else if self.search_pipeline.get().is_none() {
            Some("SearchPipelineSettingsHook")
        } else if self.knn_settings.get().is_none() {
            Some("KnnSettingsHook")
        } else if self.semantic.get().is_none() {
            Some("SemanticHook")
        } else if self.ingest_write.get().is_none() {
            Some("IngestWriteHook")
        } else if self.primary_stats.get().is_none() {
            Some("PrimaryStatsHook")
        } else if self.node_contexts.get().is_none() {
            Some("NodeContextsHook")
        } else if self.support.get().is_none() {
            Some("EngineSupportHook")
        } else {
            None
        };
        if let Some(name) = missing {
            return Err(QuorixError::Internal {
                reason: format!("required {name} was not bound at engine startup"),
                caused_by: None,
            });
        }
        Ok(())
    }
}

/// Plugin and clock handles constructed by the upper layer when creating a [`SingleNodeEngine`].
pub struct BuiltPlugins {
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub ism_clock: Arc<crate::engine_state::SingleNodeIsmClock>,
    pub clock: Arc<dyn quorix_common::QuorixClock>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub ism_engine: Arc<quorix_plugins::IsmEngine>,
    pub plugin_registry: Arc<quorix_plugins::PluginRegistry>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub scheduled_jobs_hook: Arc<dyn crate::engine_state::ScheduledJobsHook>,
}

/// Upper-layer wiring passed explicitly when constructing a [`SingleNodeEngine`].
pub trait EngineWiring: Send + Sync {
    /// Builds the live clock, plugin registry, and (when ISM is enabled) ISM engine + job hook.
    fn build_plugins(
        &self,
        engine_id: u64,
        #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))] ltr_engine: &Arc<
            quorix_plugins::LtrEngine,
        >,
    ) -> BuiltPlugins;

    /// Binds live plugin backends back to the finished `engine` `Arc`.
    fn bind_plugins(&self, _engine: &Arc<SingleNodeEngine>) {}

    /// Installs all required upward hooks on `engine` and verifies startup completeness.
    fn wire_hooks(&self, engine: &Arc<SingleNodeEngine>) -> QuorixResult<()>;
}
