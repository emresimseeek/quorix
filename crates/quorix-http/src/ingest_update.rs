//! Ingest pipelines for `_update`: the default and final pipelines of an index run over the
//! document an update writes.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{ClusterState, QuorixError, QuorixResult, SecurityContext};

use crate::engine::SingleNodeEngine;
use crate::engine_hooks::{
    BatchIngestItem, IngestWriteHook, SingleIngestInput, SingleIngestOutput, UpdateIngestInput,
    UpdateIngestOutput,
};
use crate::ingest::{IngestDoc, PipelineExecutor};

/// Default [`IngestWriteHook`] connecting `SingleNodeEngine` to ingest pipelines, automatic
/// semantic fields, and ML caller security scoping.
pub(crate) struct DefaultIngestWriteHook;

impl IngestWriteHook for DefaultIngestWriteHook {
    fn extract_pipeline_settings(&self, body: &[u8], extra: &mut BTreeMap<String, String>) {
        crate::ingest::extract_pipeline_settings(body, extra);
    }

    fn execute_single(
        &self,
        engine: &SingleNodeEngine,
        input: SingleIngestInput<'_>,
    ) -> QuorixResult<SingleIngestOutput> {
        let mut doc = IngestDoc::from_json_source(
            input.index.to_owned(),
            input.id.map(str::to_owned),
            input.routing.map(str::to_owned),
            input.source,
        )?;
        if let Some(opts) = input.seed_opts {
            doc.seed_write_options(opts);
        }
        let neural = engine.neural_provider();
        let dropped = if input.initial_pipeline.is_some() || input.final_pipeline.is_some() {
            crate::ml_handler::with_optional_ml_caller_security(input.caller, || {
                PipelineExecutor::execute_chain_with_neural(
                    input.state,
                    input.initial_pipeline,
                    input.final_pipeline,
                    &mut doc,
                    neural.as_deref(),
                )
            })?
        } else {
            false
        };
        if dropped {
            return Ok(SingleIngestOutput {
                index: doc.index,
                id: doc.id,
                routing: doc.routing,
                source: Vec::new(),
                dropped: true,
                patched_opts: None,
            });
        }
        if input.apply_semantic {
            let target_idx = match input.fixed_semantic_index {
                Some(fixed) => Some(fixed),
                None => crate::engine::resolve_semantic_target_index(input.state, &doc.index),
            };
            if let Some(target_idx) = target_idx
                && let Some(meta) = input.state.index_by_name(target_idx)
                && quorix_index::mapping_has_semantic_fields(&meta.mapping)
            {
                let mut docs = [doc];
                let mut errs = [None];
                let unrestricted = SecurityContext::unrestricted();
                let caller_sec = input.caller.unwrap_or(&unrestricted);
                let lookup = |keys: &[(String, Option<String>)]| {
                    engine.load_semantic_existing_sources(&meta.name, keys, caller_sec)
                };
                let caller_scoped = input.caller.map(|s| engine.index_security(s, &meta.name));
                crate::ml_handler::with_optional_ml_caller_security(input.caller, || {
                    crate::semantic::apply_semantic_fields_batch(
                        &meta.mapping,
                        engine.ml_state(),
                        &mut docs,
                        &mut errs,
                        neural.as_deref(),
                        Some(&lookup),
                        caller_scoped.as_deref(),
                        Some(&engine.breakers()),
                    );
                });
                if let Some(err) = errs[0].take() {
                    return Err(err);
                }
                doc = docs.into_iter().next().expect("single semantic doc");
            }
        }
        let source = doc.source_to_json_bytes();
        let patched_opts = input.seed_opts.and_then(|base| doc.write_options(base));
        Ok(SingleIngestOutput {
            index: doc.index,
            id: doc.id,
            routing: doc.routing,
            source,
            dropped: false,
            patched_opts,
        })
    }

    fn execute_batch(
        &self,
        engine: &SingleNodeEngine,
        state: &ClusterState,
        initial_pipeline: Option<&str>,
        final_pipeline: Option<&str>,
        items: &[BatchIngestItem<'_>],
        caller: Option<&SecurityContext>,
    ) -> QuorixResult<Vec<QuorixResult<SingleIngestOutput>>> {
        let mut results: Vec<Option<QuorixResult<SingleIngestOutput>>> =
            (0..items.len()).map(|_| None).collect();
        let mut docs: Vec<IngestDoc> = Vec::with_capacity(items.len());
        let mut valid_idxs: Vec<usize> = Vec::with_capacity(items.len());
        for (pos, item) in items.iter().enumerate() {
            match IngestDoc::from_json_source(
                item.index.to_owned(),
                item.id.map(str::to_owned),
                item.routing.map(str::to_owned),
                item.source,
            ) {
                Ok(doc) => {
                    docs.push(doc);
                    valid_idxs.push(pos);
                }
                Err(err) => {
                    results[pos] = Some(Err(err));
                }
            }
        }
        if docs.is_empty() {
            return Ok(results
                .into_iter()
                .map(|r| r.expect("all items failed parsing"))
                .collect());
        }
        let neural = engine.neural_provider();
        let mut errs: Vec<Option<QuorixError>> =
            crate::ml_handler::with_optional_ml_caller_security(caller, || {
                if initial_pipeline.is_some() || final_pipeline.is_some() {
                    PipelineExecutor::execute_batch_chain_with_neural(
                        state,
                        initial_pipeline,
                        final_pipeline,
                        &mut docs,
                        neural.as_deref(),
                    )
                } else {
                    Ok(vec![None; docs.len()])
                }
            })?;
        let mut by_target: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (pos, doc) in docs.iter().enumerate() {
            if doc.dropped || errs[pos].is_some() {
                continue;
            }
            let Some(target_idx) = crate::engine::resolve_semantic_target_index(state, &doc.index)
            else {
                continue;
            };
            if let Some(meta) = state.index_by_name(target_idx)
                && quorix_index::mapping_has_semantic_fields(&meta.mapping)
            {
                by_target
                    .entry(target_idx.to_owned())
                    .or_default()
                    .push(pos);
            }
        }
        crate::ml_handler::with_optional_ml_caller_security(caller, || {
            for (target_idx, positions) in by_target {
                let Some(meta) = state.index_by_name(&target_idx) else {
                    continue;
                };
                let unrestricted = SecurityContext::unrestricted();
                let caller_sec = caller.unwrap_or(&unrestricted);
                let lookup = |keys: &[(String, Option<String>)]| {
                    engine.load_semantic_existing_sources(&target_idx, keys, caller_sec)
                };
                let caller_scoped = caller.map(|s| engine.index_security(s, &target_idx));
                crate::semantic::apply_semantic_fields_subset(
                    &meta.mapping,
                    engine.ml_state(),
                    &mut docs,
                    &mut errs,
                    &positions,
                    neural.as_deref(),
                    Some(&lookup),
                    caller_scoped.as_deref(),
                    Some(&engine.breakers()),
                );
            }
        });
        for ((pos, doc), err_opt) in valid_idxs.into_iter().zip(docs).zip(errs) {
            results[pos] = Some(match err_opt {
                Some(err) => Err(err),
                None => Ok(SingleIngestOutput {
                    index: doc.index.clone(),
                    id: doc.id.clone(),
                    routing: doc.routing.clone(),
                    source: doc.source_to_json_bytes(),
                    dropped: doc.dropped,
                    patched_opts: None,
                }),
            });
        }
        Ok(results
            .into_iter()
            .map(|r| r.expect("every batch item populated"))
            .collect())
    }

    fn apply_update(
        &self,
        engine: &SingleNodeEngine,
        input: UpdateIngestInput<'_>,
        before_model: &mut dyn FnMut() -> QuorixResult<()>,
    ) -> QuorixResult<UpdateIngestOutput> {
        let mut candidate_doc = IngestDoc::from_json_source(
            input.index.to_owned(),
            Some(input.id.to_owned()),
            input.routing.map(str::to_owned),
            input.source,
        )?;
        let neural = engine.neural_provider();
        let mut ran_user_pipeline = false;
        if let Some((initial, final_p)) = input.pipelines {
            let state = input
                .state
                .expect("cluster state required when running update pipelines");
            ran_user_pipeline = true;
            let dropped =
                crate::ml_handler::with_optional_ml_caller_security(input.caller, || {
                    PipelineExecutor::execute_chain_with_neural(
                        state,
                        initial,
                        final_p,
                        &mut candidate_doc,
                        neural.as_deref(),
                    )
                })?;
            if dropped {
                return Ok(UpdateIngestOutput::Dropped);
            }
        }
        let prev_doc = input
            .prev_source
            .map(|src| {
                IngestDoc::from_json_source(
                    input.index.to_owned(),
                    Some(input.id.to_owned()),
                    input.routing.map(str::to_owned),
                    src,
                )
            })
            .transpose()?;
        let caller_scoped = input.caller.map(|s| engine.index_security(s, input.index));
        let sem_modified =
            crate::ml_handler::with_optional_ml_caller_security(input.caller, || {
                crate::semantic::apply_semantic_fields_update(
                    input.mapping,
                    engine.ml_state(),
                    &mut candidate_doc,
                    prev_doc.as_ref().map(|d| &d.source),
                    neural.as_deref(),
                    caller_scoped.as_deref(),
                    Some(&engine.breakers()),
                    Some(before_model),
                )
            })?;
        Ok(UpdateIngestOutput::Applied {
            source: (ran_user_pipeline || sem_modified)
                .then(|| candidate_doc.source_to_json_bytes()),
        })
    }
}
