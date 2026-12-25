//! Ingest pipelines of a write to an index that does not exist yet. OpenSearch runs them before
//! it creates the index, so a pipeline that changes `_index` creates only the index it names.

use super::*;

/// What the pipelines of a write to a missing index decided.
pub(super) enum Rerouted {
    /// The document was dropped.
    Dropped(Box<WriteOutcome>),
    /// The document goes to another index, already processed.
    To {
        index: String,
        id: Option<String>,
        source: Vec<u8>,
        opts: Box<WriteOptions>,
    },
}

/// Result of running ingest pipelines before routing a document to its shard primary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutedPipelineOutput {
    /// Resulting target index (may have been rewritten by the pipeline).
    pub index: String,
    /// Resulting document id (may have been rewritten or set by the pipeline).
    pub id: Option<String>,
    /// Resulting routing value (may have been rewritten or set by the pipeline).
    pub routing: Option<String>,
    /// Rewritten JSON `_source` bytes.
    pub source: Vec<u8>,
    /// `true` when a processor dropped the document.
    pub dropped: bool,
}

impl SingleNodeEngine {
    /// Runs the resolved initial and final ingest pipelines for a write before shard routing,
    /// using the engine's neural inference provider and pipeline execution path. Returns
    /// `Ok(None)` when no pipeline applies.
    pub fn run_ingest_pipeline(
        &self,
        index: &str,
        id: Option<&str>,
        routing: Option<&str>,
        source: &[u8],
        override_pipeline: Option<&str>,
    ) -> QuorixResult<Option<RoutedPipelineOutput>> {
        let (initial, final_p) = self.resolve_ingest_pipelines(index, override_pipeline);
        if initial.is_none() && final_p.is_none() {
            return Ok(None);
        }
        let state = self.store.current_state();
        let mut doc = crate::ingest::IngestDoc::from_json_source(
            index.to_owned(),
            id.map(str::to_owned),
            routing.map(str::to_owned),
            source,
        )?;
        let neural = self.effective_neural_provider();
        let dropped = crate::ingest::PipelineExecutor::execute_chain_with_neural(
            &state,
            initial.as_deref(),
            final_p.as_deref(),
            &mut doc,
            Some(neural.as_ref()),
        )?;
        Ok(Some(RoutedPipelineOutput {
            index: doc.index.clone(),
            id: doc.id.clone(),
            routing: doc.routing.clone(),
            source: doc.source_to_json_bytes(),
            dropped,
        }))
    }

    /// The refusal of a write with `require_alias` to `index`, which is no alias.
    fn require_alias_refusal(&self, index: &str) -> QuorixResult<()> {
        if self.store.current_state().alias(index).is_some() {
            return Ok(());
        }
        Err(QuorixError::ResourceNotFound {
            resource_type: "index_or_alias".to_owned(),
            resource_id: index.to_owned(),
            reason: format!(
                "no such index [{index}] and [require_alias] request flag is [true] and [{index}] is not an alias"
            ),
        })
    }

    /// Runs the pipelines of `index` when the index does not exist, so they can name another
    /// index before anything is created. `None` when nothing changed and the normal path runs the
    /// pipelines (a pipeline is a function of the document, so its first run is discarded).
    pub(super) fn pipelines_before_creation(
        &self,
        index: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
    ) -> QuorixResult<Option<Rerouted>> {
        if opts.pipeline_done || (opts.pipeline.as_deref() == Some("_none") && !opts.require_alias)
        {
            return Ok(None);
        }
        let state = self.store.current_state();
        if state.data_stream(index).is_some()
            || self.exists_index(index)
            || self.resolve_write_alias_target(index)?.is_some()
        {
            return Ok(None);
        }
        let (initial, final_p) = self.resolve_ingest_pipelines(index, opts.pipeline.as_deref());
        if initial.is_none() && final_p.is_none() {
            if opts.require_alias {
                self.require_alias_refusal(index)?;
            }
            return Ok(None);
        }
        let mut doc = crate::ingest::IngestDoc::from_json_source(
            index.to_owned(),
            id.map(str::to_owned),
            opts.routing.clone(),
            source,
        )?;
        doc.seed_write_options(opts);
        let neural = self.effective_neural_provider();
        let dropped = crate::ingest::PipelineExecutor::execute_chain_with_neural(
            &state,
            initial.as_deref(),
            final_p.as_deref(),
            &mut doc,
            Some(neural.as_ref()),
        )?;
        if dropped {
            return Ok(Some(Rerouted::Dropped(Box::new(WriteOutcome {
                index: doc.index,
                shard: 0,
                id: doc.id.unwrap_or_default(),
                version: 0,
                result: WriteResult::Noop,
                seq_no: -1,
                primary_term: 0,
                forced_refresh: false,
                shards: ShardAck::single(),
            }))));
        }
        let target = if doc.index == index {
            index
        } else {
            &doc.index
        };
        if opts.require_alias {
            self.require_alias_refusal(target)?;
        }
        if doc.index == index {
            return Ok(None);
        }
        let bytes = doc.source_to_json_bytes();
        let mut patched = doc.write_options(opts).unwrap_or_else(|| opts.clone());
        patched.pipeline = Some("_none".to_owned());
        patched.require_alias = false;
        Ok(Some(Rerouted::To {
            index: doc.index,
            id: doc.id,
            source: bytes,
            opts: Box::new(patched),
        }))
    }
}
