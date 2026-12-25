//! Ingest pipelines for `_update`: the default and final pipelines of an index run over the
//! document an update writes.

#![deny(unsafe_code)]

use quorix_common::QuorixResult;

use crate::engine::{SingleNodeEngine, WriteOutcome, WriteResult};
use crate::ingest::{IngestDoc, PipelineExecutor};
use crate::replication::ShardAck;

/// Default and final pipeline of an index.
pub(crate) type UpdatePipelines = (Option<String>, Option<String>);

impl SingleNodeEngine {
    /// The user ingest pipelines of `index`, `None` when it has none. Must be called before the
    /// shard is locked.
    pub(crate) fn update_pipelines(
        &self,
        index: &str,
        requested: Option<&str>,
    ) -> Option<UpdatePipelines> {
        let (initial, final_p) = self.resolve_ingest_pipelines(index, requested);
        (initial.is_some() || final_p.is_some()).then_some((initial, final_p))
    }

    /// Runs `pipelines` over `source` (without semantic fields). Returns `None` when a processor
    /// dropped the document.
    pub(crate) fn run_update_pipelines(
        &self,
        pipelines: &UpdatePipelines,
        index: &str,
        id: &str,
        routing: Option<String>,
        source: &[u8],
    ) -> QuorixResult<Option<Vec<u8>>> {
        let mut doc =
            IngestDoc::from_json_source(index.to_owned(), Some(id.to_owned()), routing, source)?;
        let state = self.store.current_state();
        let neural = self.effective_neural_provider();
        let dropped = PipelineExecutor::execute_chain_with_neural(
            &state,
            pipelines.0.as_deref(),
            pipelines.1.as_deref(),
            &mut doc,
            Some(neural.as_ref()),
        )?;
        Ok((!dropped).then(|| doc.source_to_json_bytes()))
    }
}

/// Outcome of an update whose document a pipeline dropped.
pub(crate) fn dropped_update_outcome(index: &str, id: &str) -> WriteOutcome {
    WriteOutcome {
        index: index.to_owned(),
        shard: 0,
        id: id.to_owned(),
        version: 0,
        result: WriteResult::Noop,
        seq_no: -1,
        primary_term: 0,
        forced_refresh: false,
        shards: ShardAck::single(),
    }
}
