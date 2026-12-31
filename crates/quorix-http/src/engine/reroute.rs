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

/// Input document for [`SingleNodeEngine::run_ingest_pipeline_batch`].
#[derive(Debug, Clone, Copy)]
pub struct RoutedPipelineJob<'a> {
    /// Target index or alias name.
    pub index: &'a str,
    /// Optional document id.
    pub id: Option<&'a str>,
    /// Optional routing value.
    pub routing: Option<&'a str>,
    /// Raw JSON `_source` bytes.
    pub source: &'a [u8],
    /// Optional per-item `pipeline` override.
    pub override_pipeline: Option<&'a str>,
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
        sec: Option<&SecurityContext>,
    ) -> QuorixResult<Option<RoutedPipelineOutput>> {
        let (initial, final_p) = self.resolve_ingest_pipelines(index, override_pipeline);
        let state = self.store.current_state();
        let initial_has_semantic = crate::semantic::index_has_semantic_fields(&state, index);
        if initial.is_none() && final_p.is_none() && !initial_has_semantic {
            return Ok(None);
        }
        let caller = crate::ml_handler::resolve_ml_caller_security(self, sec)?;
        let mut doc = crate::ingest::IngestDoc::from_json_source(
            index.to_owned(),
            id.map(str::to_owned),
            routing.map(str::to_owned),
            source,
        )?;
        let neural = self.neural_provider();
        let (dropped, doc) = crate::ml_handler::with_optional_ml_caller_security(caller, || {
            let dropped = if initial.is_some() || final_p.is_some() {
                crate::ingest::PipelineExecutor::execute_chain_with_neural(
                    &state,
                    initial.as_deref(),
                    final_p.as_deref(),
                    &mut doc,
                    neural.as_deref(),
                )?
            } else {
                false
            };
            if !dropped
                && let Some(target_idx) =
                    crate::semantic::resolve_semantic_target_index(&state, &doc.index)
                && let Some(meta) = state.index_by_name(target_idx)
                && quorix_index::mapping_has_semantic_fields(&meta.mapping)
            {
                let mut docs = [doc];
                let mut errs = [None];
                let unrestricted = SecurityContext::unrestricted();
                let caller_sec = caller.unwrap_or(&unrestricted);
                let lookup = |keys: &[(String, Option<String>)]| {
                    self.load_semantic_existing_docs(&meta.name, keys, caller_sec)
                };
                let caller_scoped = caller.map(|s| self.index_security(s, &meta.name));
                crate::semantic::apply_semantic_fields_batch(
                    &meta.mapping,
                    self.ml_state(),
                    &mut docs,
                    &mut errs,
                    neural.as_deref(),
                    Some(&lookup),
                    caller_scoped.as_deref(),
                    Some(&self.breakers()),
                );
                if let Some(err) = errs[0].take() {
                    return Err(err);
                }
                doc = docs.into_iter().next().expect("single semantic doc");
            }
            Ok((dropped, doc))
        })?;
        Ok(Some(RoutedPipelineOutput {
            index: doc.index.clone(),
            id: doc.id.clone(),
            routing: doc.routing.clone(),
            source: doc.source_to_json_bytes(),
            dropped,
        }))
    }

    /// Batch variant of [`Self::run_ingest_pipeline`]: groups jobs sharing the same resolved
    /// pipeline chain and coalesces neural pipeline and semantic field calls without cloning docs.
    pub fn run_ingest_pipeline_batch(
        &self,
        jobs: &[RoutedPipelineJob<'_>],
        sec: Option<&SecurityContext>,
    ) -> Vec<QuorixResult<Option<RoutedPipelineOutput>>> {
        let mut results: Vec<QuorixResult<Option<RoutedPipelineOutput>>> =
            (0..jobs.len()).map(|_| Ok(None)).collect();
        if jobs.is_empty() {
            return results;
        }
        let state = self.store.current_state();
        type GroupKey = (Option<String>, Option<String>, Option<String>);
        type ResolvedKey<'a> = (&'a str, Option<&'a str>);
        type ResolvedVal = (Option<String>, Option<String>, bool);
        let mut groups: BTreeMap<GroupKey, Vec<usize>> = BTreeMap::new();
        let mut resolved_cache: HashMap<ResolvedKey<'_>, ResolvedVal> = HashMap::new();

        for (i, job) in jobs.iter().enumerate() {
            let (initial, final_p, has_semantic) = resolved_cache
                .entry((job.index, job.override_pipeline))
                .or_insert_with(|| {
                    let (init, fin) =
                        self.resolve_ingest_pipelines(job.index, job.override_pipeline);
                    let sem = crate::semantic::index_has_semantic_fields(&state, job.index);
                    (init, fin, sem)
                });
            if initial.is_some() || final_p.is_some() || *has_semantic {
                let sem_hint = has_semantic.then(|| job.index.to_owned());
                groups
                    .entry((initial.clone(), final_p.clone(), sem_hint))
                    .or_default()
                    .push(i);
            }
        }
        if groups.is_empty() {
            return results;
        }
        let caller = match crate::ml_handler::resolve_ml_caller_security(self, sec) {
            Ok(caller) => caller,
            Err(err) => {
                for idxs in groups.into_values() {
                    for job_idx in idxs {
                        results[job_idx] = Err(err.clone());
                    }
                }
                return results;
            }
        };
        let neural = self.neural_provider();
        for ((initial, final_p, _sem_hint), idxs) in groups {
            let mut docs: Vec<crate::ingest::IngestDoc> = Vec::with_capacity(idxs.len());
            let mut valid_idxs: Vec<usize> = Vec::with_capacity(idxs.len());
            for &job_idx in &idxs {
                let job = &jobs[job_idx];
                match crate::ingest::IngestDoc::from_json_source(
                    job.index.to_owned(),
                    job.id.map(str::to_owned),
                    job.routing.map(str::to_owned),
                    job.source,
                ) {
                    Ok(doc) => {
                        docs.push(doc);
                        valid_idxs.push(job_idx);
                    }
                    Err(err) => {
                        results[job_idx] = Err(err);
                    }
                }
            }
            if docs.is_empty() {
                continue;
            }
            let mut errs: Vec<Option<QuorixError>> =
                crate::ml_handler::with_optional_ml_caller_security(caller, || {
                    if initial.is_some() || final_p.is_some() {
                        crate::ingest::PipelineExecutor::execute_batch_chain_with_neural(
                            &state,
                            initial.as_deref(),
                            final_p.as_deref(),
                            &mut docs,
                            neural.as_deref(),
                        )
                    } else {
                        Ok(vec![None; docs.len()])
                    }
                })
                .unwrap_or_else(|batch_err| {
                    for job_idx in &valid_idxs {
                        results[*job_idx] = Err(batch_err.clone());
                    }
                    Vec::new()
                });
            if errs.is_empty() && !docs.is_empty() {
                continue;
            }
            let mut by_target: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for (pos, doc) in docs.iter().enumerate() {
                if doc.dropped || errs[pos].is_some() {
                    continue;
                }
                let Some(target_idx) =
                    crate::semantic::resolve_semantic_target_index(&state, &doc.index)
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
                        self.load_semantic_existing_docs(&target_idx, keys, caller_sec)
                    };
                    let caller_scoped = caller.map(|s| self.index_security(s, &target_idx));
                    crate::semantic::apply_semantic_fields_subset(
                        &meta.mapping,
                        self.ml_state(),
                        &mut docs,
                        &mut errs,
                        &positions,
                        neural.as_deref(),
                        Some(&lookup),
                        caller_scoped.as_deref(),
                        Some(&self.breakers()),
                    );
                }
            });
            for ((job_idx, doc), err_opt) in valid_idxs.into_iter().zip(docs).zip(errs) {
                results[job_idx] = match err_opt {
                    Some(err) => Err(err),
                    None => Ok(Some(RoutedPipelineOutput {
                        index: doc.index.clone(),
                        id: doc.id.clone(),
                        routing: doc.routing.clone(),
                        source: doc.source_to_json_bytes(),
                        dropped: doc.dropped,
                    })),
                };
            }
        }
        results
    }

    /// The refusal of a write with `require_alias` to `index`, which is no alias.
    pub(crate) fn require_alias_refusal(&self, index: &str) -> QuorixResult<()> {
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
        let neural = self.neural_provider();
        let dropped =
            crate::ml_handler::with_optional_ml_caller_security(opts.user.as_ref(), || {
                crate::ingest::PipelineExecutor::execute_chain_with_neural(
                    &state,
                    initial.as_deref(),
                    final_p.as_deref(),
                    &mut doc,
                    neural.as_deref(),
                )
            })?;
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
        let resolved_index = crate::index_date_math::resolve_text(&doc.index)?;
        let target = if doc.index == index {
            index
        } else {
            &resolved_index
        };
        if opts.require_alias {
            self.require_alias_refusal(target)?;
        }
        if resolved_index == index {
            return Ok(None);
        }
        let bytes = doc.source_to_json_bytes();
        let mut patched = doc.write_options(opts).unwrap_or_else(|| opts.clone());
        patched.pipeline = Some("_none".to_owned());
        patched.require_alias = false;
        Ok(Some(Rerouted::To {
            index: resolved_index,
            id: doc.id,
            source: bytes,
            opts: Box::new(patched),
        }))
    }
}
