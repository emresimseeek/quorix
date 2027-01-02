//! Wires the default handler-layer upward hooks into a newly constructed [`SingleNodeEngine`].

use std::sync::Arc;
use std::time::Instant;

use quorix_common::{QuorixResult, ThreadPoolRegistry};

use crate::engine::{EngineMetadataStore, NodePersistence, SingleNodeEngine};
use crate::engine_hooks::{BuiltPlugins, EngineSupportHook, EngineWiring, NodeContextsHook};

struct DefaultEngineSupportHook;

impl EngineSupportHook for DefaultEngineSupportHook {
    fn sltr_resolver(
        &self,
        engine: &SingleNodeEngine,
        sec: &quorix_common::SecurityContext,
    ) -> Option<Arc<dyn quorix_query::sltr::SltrResolver>> {
        crate::ltr_sltr::resolver_for(engine, sec)
    }
}

struct DefaultNodeContextsHook;

impl NodeContextsHook for DefaultNodeContextsHook {
    fn sweep_contexts(&self, engine_id: u64, now: Instant) {
        crate::core_handler::steps::sweep_node_steps(engine_id, now);
        crate::remote_clusters::sweep_remote_contexts(engine_id, now);
        crate::sql_remote::sweep_sql_scan_steps(engine_id, now);
    }

    fn remote_scroll_context_count(&self, engine_id: u64) -> usize {
        crate::remote_clusters::scroll_context_count(engine_id)
    }

    fn remote_pit_context_count(&self, engine_id: u64) -> usize {
        crate::remote_clusters::pit_context_count(engine_id)
    }
}

fn release_engine_instance(engine_id: u64) {
    crate::core_handler::steps::release_node_steps(engine_id);
    crate::remote_clusters::release_remote_contexts(engine_id);
    crate::sql_remote::release_sql_scan_steps(engine_id);
    crate::security_gate::release_http_security_state(engine_id);
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    {
        crate::ism_live_backend::release_ism_backend(engine_id);
        crate::alerting_jobs::release_job_hooks(engine_id);
    }
}

/// Standard HTTP-layer wiring installed on every production and HTTP-test [`SingleNodeEngine`].
pub struct HttpEngineWiring;

impl EngineWiring for HttpEngineWiring {
    fn build_plugins(
        &self,
        engine_id: u64,
        #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))] ltr_engine: &Arc<
            quorix_plugins::LtrEngine,
        >,
    ) -> BuiltPlugins {
        #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
        {
            let ism_clock = Arc::new(crate::engine_state::SingleNodeIsmClock::new());
            let clock: Arc<dyn quorix_common::QuorixClock> =
                Arc::clone(&ism_clock) as Arc<dyn quorix_common::QuorixClock>;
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
                Arc::clone(ltr_engine),
            ));
            let job_hooks = crate::alerting_jobs::JobHooks::new();
            job_hooks.register(&plugin_registry, &ism_backend);
            crate::ism_live_backend::set_ism_backend(engine_id, ism_backend);
            crate::alerting_jobs::set_job_hooks(engine_id, job_hooks);
            BuiltPlugins {
                ism_clock,
                clock,
                ism_engine,
                plugin_registry,
                scheduled_jobs_hook: Arc::new(crate::alerting_jobs::DefaultScheduledJobsHook),
            }
        }
        #[cfg(not(any(feature = "all-plugins", feature = "plugin-ism")))]
        {
            let _ = engine_id;
            BuiltPlugins {
                clock: Arc::new(quorix_common::SystemClock::new()),
                plugin_registry: Arc::new(quorix_plugins::PluginRegistry::with_compiled_plugins()),
            }
        }
    }

    fn bind_plugins(&self, engine: &Arc<SingleNodeEngine>) {
        #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
        {
            if let Some(backend) = crate::ism_live_backend::ism_backend(engine) {
                backend.bind(engine);
            }
            if let Some(hooks) = crate::alerting_jobs::job_hooks(engine) {
                hooks.bind(engine);
            }
        }
        #[cfg(not(any(feature = "all-plugins", feature = "plugin-ism")))]
        let _ = engine;
    }

    fn wire_hooks(&self, engine: &Arc<SingleNodeEngine>) -> QuorixResult<()> {
        engine.register_instance_release(release_engine_instance);
        engine.bind_local_node_hook(Arc::new(crate::by_query::DefaultLocalNodeHook));
        engine.bind_bulk_access_hook(Arc::new(crate::access::DefaultBulkAccessHook));
        engine.bind_search_pipeline_settings_hook(Arc::new(
            crate::search_pipeline_handler::DefaultSearchPipelineSettingsHook,
        ));
        engine.bind_knn_settings_hook(Arc::new(crate::knn_handler::DefaultKnnSettingsHook));
        engine.bind_semantic_hook(Arc::new(crate::semantic::DefaultSemanticHook));
        engine.bind_ingest_write_hook(Arc::new(crate::ingest_update::DefaultIngestWriteHook));
        engine.bind_primary_stats_hook(Arc::new(crate::job_access::DefaultPrimaryStatsHook));
        engine.bind_node_contexts_hook(Arc::new(DefaultNodeContextsHook));
        engine.bind_engine_support_hook(Arc::new(DefaultEngineSupportHook));
        engine.verify_engine_hooks()
    }
}

/// Creates a [`SingleNodeEngine`] wired with all HTTP, plugin, and security hooks.
pub fn new_engine() -> QuorixResult<Arc<SingleNodeEngine>> {
    SingleNodeEngine::new_with_wiring(&HttpEngineWiring)
}

/// Creates a [`SingleNodeEngine`] over `pools` wired with all HTTP, plugin, and security hooks.
pub fn engine_with_pools(pools: Arc<ThreadPoolRegistry>) -> QuorixResult<Arc<SingleNodeEngine>> {
    SingleNodeEngine::with_pools_and_wiring(pools, &HttpEngineWiring)
}

/// Creates a [`SingleNodeEngine`] backed by a local metadata store wired with all HTTP hooks.
pub fn engine_with_store_and_persistence(
    store: Arc<quorix_common::LocalWalMetadataStore>,
    pools: Arc<ThreadPoolRegistry>,
    indexing_buffer_bytes: usize,
    persistence: Option<Arc<dyn NodePersistence>>,
) -> QuorixResult<Arc<SingleNodeEngine>> {
    SingleNodeEngine::with_store_and_persistence_and_wiring(
        store,
        pools,
        indexing_buffer_bytes,
        persistence,
        &HttpEngineWiring,
    )
}

/// Creates a [`SingleNodeEngine`] backed by an [`EngineMetadataStore`] wired with all HTTP hooks.
pub fn engine_with_engine_store_and_persistence(
    store: Arc<EngineMetadataStore>,
    pools: Arc<ThreadPoolRegistry>,
    indexing_buffer_bytes: usize,
    persistence: Option<Arc<dyn NodePersistence>>,
) -> QuorixResult<Arc<SingleNodeEngine>> {
    SingleNodeEngine::with_engine_store_and_persistence_and_wiring(
        store,
        pools,
        indexing_buffer_bytes,
        persistence,
        &HttpEngineWiring,
    )
}
