//! Ingest pipelines of a write to an index that does not exist yet. OpenSearch runs them before
//! it creates the index, so a pipeline that changes `_index` creates only the index it names.

use super::*;

/// Resolves `index` through a write alias or data stream to the concrete index that receives
/// writes. Returns `None` when `index` is an alias without an unambiguous write index.
#[must_use]
pub(crate) fn resolve_semantic_target_index<'a>(
    state: &'a ClusterState,
    index: &'a str,
) -> Option<&'a str> {
    let aliased = if state.alias(index).is_some() {
        state.write_index_for_alias(index)?
    } else {
        index
    };
    Some(
        state
            .data_stream(aliased)
            .and_then(|ds| ds.current_write_index())
            .unwrap_or(aliased),
    )
}

/// Returns `true` when `index` currently exists in `state` (directly, via a write alias, or via
/// a data stream) and declares at least one semantic field.
#[must_use]
pub(crate) fn index_has_semantic_fields(state: &ClusterState, index: &str) -> bool {
    let Some(target) = resolve_semantic_target_index(state, index) else {
        return false;
    };
    state
        .index_by_name(target)
        .is_some_and(|meta| quorix_index::mapping_has_semantic_fields(&meta.mapping))
}

fn is_anonymous_unrestricted(sec: &SecurityContext) -> bool {
    sec.principal.username.is_empty()
        && sec.principal.roles.is_empty()
        && crate::field_rules::is_unrestricted(sec)
}

/// Validates and selects the caller identity for ML pipeline execution.
///
/// In a clustered node with enforced security, missing or anonymous unrestricted callers are
/// refused so model-group access control cannot be bypassed on inter-node or forwarded paths.
pub(crate) fn resolve_ml_caller_security<'a>(
    engine: &SingleNodeEngine,
    sec: Option<&'a SecurityContext>,
) -> QuorixResult<Option<&'a SecurityContext>> {
    let require_user = engine.cluster().is_clustered() && engine.is_security_enforced();
    match sec {
        Some(s) if !is_anonymous_unrestricted(s) => Ok(Some(s)),
        Some(s) if !require_user => Ok(Some(s)),
        None if !require_user => Ok(None),
        _ => Err(QuorixError::Forbidden {
            reason: "User doesn't have privilege to perform this operation on this model"
                .to_owned(),
        }),
    }
}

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
        let initial_has_semantic = index_has_semantic_fields(&state, index);
        if initial.is_none() && final_p.is_none() && !initial_has_semantic {
            return Ok(None);
        }
        let caller = resolve_ml_caller_security(self, sec)?;
        let out = self.hooks.ingest_write().execute_single(
            self,
            crate::engine_hooks::SingleIngestInput {
                state: &state,
                index,
                id,
                routing,
                source,
                initial_pipeline: initial.as_deref(),
                final_pipeline: final_p.as_deref(),
                seed_opts: None,
                apply_semantic: true,
                fixed_semantic_index: None,
                caller,
            },
        )?;
        Ok(Some(RoutedPipelineOutput {
            index: out.index,
            id: out.id,
            routing: out.routing,
            source: out.source,
            dropped: out.dropped,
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
                    let sem = index_has_semantic_fields(&state, job.index);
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
        let caller = match resolve_ml_caller_security(self, sec) {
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
        for ((initial, final_p, _sem_hint), idxs) in groups {
            let batch_items: Vec<crate::engine_hooks::BatchIngestItem<'_>> = idxs
                .iter()
                .map(|&job_idx| {
                    let job = &jobs[job_idx];
                    crate::engine_hooks::BatchIngestItem {
                        index: job.index,
                        id: job.id,
                        routing: job.routing,
                        source: job.source,
                    }
                })
                .collect();
            let batch_out = match self.hooks.ingest_write().execute_batch(
                self,
                &state,
                initial.as_deref(),
                final_p.as_deref(),
                &batch_items,
                caller,
            ) {
                Ok(out) => out,
                Err(batch_err) => {
                    for job_idx in idxs {
                        results[job_idx] = Err(batch_err.clone());
                    }
                    continue;
                }
            };
            for (job_idx, item_res) in idxs.into_iter().zip(batch_out) {
                results[job_idx] = item_res.map(|out| {
                    Some(RoutedPipelineOutput {
                        index: out.index,
                        id: out.id,
                        routing: out.routing,
                        source: out.source,
                        dropped: out.dropped,
                    })
                });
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
        let out = self.hooks.ingest_write().execute_single(
            self,
            crate::engine_hooks::SingleIngestInput {
                state: &state,
                index,
                id,
                routing: opts.routing.as_deref(),
                source,
                initial_pipeline: initial.as_deref(),
                final_pipeline: final_p.as_deref(),
                seed_opts: Some(opts),
                apply_semantic: false,
                fixed_semantic_index: None,
                caller: opts.user.as_ref(),
            },
        )?;
        if out.dropped {
            return Ok(Some(Rerouted::Dropped(Box::new(WriteOutcome {
                index: out.index,
                shard: 0,
                id: out.id.unwrap_or_default(),
                version: 0,
                result: WriteResult::Noop,
                seq_no: -1,
                primary_term: 0,
                forced_refresh: false,
                shards: ShardAck::single(),
            }))));
        }
        let resolved_index = crate::index_date_math::resolve_text(&out.index)?;
        let target = if out.index == index {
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
        let mut patched = out.patched_opts.unwrap_or_else(|| opts.clone());
        patched.pipeline = Some("_none".to_owned());
        patched.require_alias = false;
        Ok(Some(Rerouted::To {
            index: resolved_index,
            id: out.id,
            source: out.source,
            opts: Box::new(patched),
        }))
    }
}
