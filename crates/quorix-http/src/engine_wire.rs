//! Wires the default handler-layer upward hooks into a newly constructed [`SingleNodeEngine`].

use std::sync::Arc;

use quorix_common::QuorixResult;

use crate::engine::SingleNodeEngine;

/// Binds every required upward hook on `engine` and verifies startup completeness.
pub(crate) fn wire_default_hooks(engine: &Arc<SingleNodeEngine>) -> QuorixResult<()> {
    engine.bind_local_node_hook(Arc::new(crate::by_query::DefaultLocalNodeHook));
    engine.bind_bulk_access_hook(Arc::new(crate::access::DefaultBulkAccessHook));
    engine.bind_search_pipeline_settings_hook(Arc::new(
        crate::search_pipeline_handler::DefaultSearchPipelineSettingsHook,
    ));
    engine.bind_knn_settings_hook(Arc::new(crate::knn_handler::DefaultKnnSettingsHook));
    engine.bind_semantic_hook(Arc::new(crate::semantic::DefaultSemanticHook));
    engine.bind_ingest_write_hook(Arc::new(crate::ingest_update::DefaultIngestWriteHook));
    engine.bind_primary_stats_hook(Arc::new(crate::job_access::DefaultPrimaryStatsHook));
    engine.verify_engine_hooks()
}
