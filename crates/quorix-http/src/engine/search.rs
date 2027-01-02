use super::*;

impl SingleNodeEngine {
    /// Fails when `query` needs model inference for `scope` and the node has no matching provider.
    pub(crate) fn require_embedding_provider_for_scope(
        &self,
        scope: &SearchScope,
        query: &Query,
    ) -> QuorixResult<()> {
        quorix_search::validate_neural_sparse_conflicts(query)?;
        if self.neural_provider().is_some() {
            return Ok(());
        }
        if quorix_search::contains_pending_neural_sparse(query) {
            let model_id = quorix_search::pending_neural_sparse_model_id(query);
            return Err(no_embedding_provider(model_id));
        }
        if !quorix_query::neural::contains_neural(query) {
            return Ok(());
        }
        if !scope.snapshot.shards.is_empty()
            && scope.snapshot.shards.iter().all(|shard| {
                let mapping = shard.unscoped_mapping.load();
                !self
                    .hooks
                    .semantic()
                    .query_needs_model_for_mapping(query, &mapping)
            })
        {
            return Ok(());
        }
        if self.embedding_provider().is_some() {
            let needs_dense = scope.snapshot.shards.iter().any(|shard| {
                let mapping = shard.unscoped_mapping.load();
                self.hooks
                    .semantic()
                    .query_needs_dense_embedding_for_mapping(query, &mapping)
            });
            if needs_dense || scope.snapshot.shards.is_empty() {
                return Ok(());
            }
        }
        let model_id = scope
            .snapshot
            .shards
            .iter()
            .find_map(|shard| {
                let mapping = shard.unscoped_mapping.load();
                self.hooks
                    .semantic()
                    .first_neural_model_id(query, Some(&mapping))
            })
            .or_else(|| self.hooks.semantic().first_neural_model_id(query, None));
        Err(no_embedding_provider(model_id.as_deref()))
    }

    pub(crate) fn rewrite_neural_for_search_with_mapping_and_analyzers(
        &self,
        query: &Query,
        mapping: Option<&IndexMapping>,
        analyzers: Option<&AnalyzerRegistry>,
        record_stats: bool,
    ) -> QuorixResult<Query> {
        if record_stats {
            self.neural_stats.record_query_presence(query);
        }
        let mut current = query.clone();
        if let Some(mapping) = mapping
            && quorix_query::neural::contains_neural(&current)
            && quorix_index::mapping_has_semantic_fields(mapping)
        {
            let (rewritten, text_embeddings) = self
                .hooks
                .semantic()
                .rewrite_semantic_neural(self, &current, mapping)?;
            if record_stats && text_embeddings > 0 {
                self.neural_stats
                    .text_embedding_requests
                    .fetch_add(text_embeddings as u64, Ordering::Relaxed);
            }
            current = rewritten;
        }
        if quorix_query::neural::contains_neural(&current) {
            let explicit = self.embedding_provider();
            let (rewritten, stats) = if let Some(ref provider) = explicit {
                quorix_query::rewrite_neural_queries(&current, provider.as_ref())?
            } else if let Some(neural) = self.neural_provider() {
                let adapter = quorix_search::NeuralEmbeddingAdapter(neural);
                quorix_query::rewrite_neural_queries(&current, &adapter)?
            } else {
                let model_id = self.hooks.semantic().first_neural_model_id(&current, None);
                return Err(no_embedding_provider(model_id.as_deref()));
            };
            if record_stats {
                self.neural_stats.record_rewrite(stats);
            }
            current = rewritten;
        }
        let has_model_pending = quorix_search::contains_pending_neural_sparse(&current);
        let neural = self.neural_provider();
        if has_model_pending && neural.is_none() {
            let model_id = quorix_search::pending_neural_sparse_model_id(&current);
            return Err(no_embedding_provider(model_id));
        }
        let effective_analyzers = analyzers.unwrap_or(&self.analyzers);
        let (rewritten, _count) = quorix_search::rewrite_neural_sparse_queries_with_analyzers(
            &current,
            Some(effective_analyzers),
            neural.as_deref(),
        )?;
        Ok(rewritten)
    }

    /// Runs `run` over `scope`. When it fails on a shard error and the scope has several indices
    /// (or several physical units), each index/unit runs alone to isolate failures; the others
    /// run again without the failing ones. The run fails when all fail, when `allow_partial` is
    /// not set and one fails, or when the error does not come from a single target.
    pub(crate) fn run_partial<T>(
        &self,
        scope: &SearchScope,
        allow_partial: bool,
        run: impl Fn(&SearchScope) -> QuorixResult<T>,
    ) -> QuorixResult<PartialRun<T>> {
        if scope.has_unit_groups() {
            let total = scope.snapshot.units.len();
            let all: Vec<usize> = (0..scope.indices.len()).collect();
            let err = match run(scope) {
                Ok(value) => {
                    return Ok(PartialRun {
                        value,
                        scope: scope.clone(),
                        kept: all,
                        failures: Vec::new(),
                    });
                }
                Err(err) => err,
            };
            if total == 0 || !is_shard_error(&err) {
                return Err(err);
            }
            if total < 2 {
                let unit = &scope.snapshot.units[0];
                let failures =
                    vec![self.unit_failure(&scope.indices[unit.target], unit.shard.key.shard, err)];
                return Err(failed_phase(1, failures));
            }
            let mut failures = Vec::new();
            let mut kept_units = Vec::new();
            let mut counted = Vec::new();
            for (unit_idx, unit) in scope.snapshot.units.iter().enumerate() {
                match run(&scope.restrict_units(&[unit_idx])) {
                    Ok(_) => kept_units.push(unit_idx),
                    Err(alone) if is_shard_error(&alone) => {
                        if crate::search_phase::fails_after_statistics(&alone) {
                            counted
                                .extend_from_slice(&scope.snapshot.segments[unit.segments.clone()]);
                        }
                        failures.push(self.unit_failure(
                            &scope.indices[unit.target],
                            unit.shard.key.shard,
                            alone,
                        ));
                    }
                    Err(alone) => return Err(alone),
                }
            }
            if failures.is_empty() {
                return Err(err);
            }
            if kept_units.is_empty() || !allow_partial {
                return Err(failed_phase(total, failures));
            }
            let mut restricted = scope.restrict_units(&kept_units);
            restricted.counted = counted;
            let value = run(&restricted)?;
            let kept: Vec<usize> = (0..restricted.indices.len()).collect();
            return Ok(PartialRun {
                value,
                scope: restricted,
                kept,
                failures,
            });
        }
        let total = scope.indices.len();
        let all: Vec<usize> = (0..total).collect();
        let err = match run(scope) {
            Ok(value) => {
                return Ok(PartialRun {
                    value,
                    scope: scope.clone(),
                    kept: all,
                    failures: Vec::new(),
                });
            }
            Err(err) => err,
        };
        if total == 0 || !is_shard_error(&err) {
            return Err(err);
        }
        if total < 2 {
            let failures = scope
                .indices
                .iter()
                .map(|index| self.shard_failure(index, err.clone()))
                .collect();
            return Err(failed_phase(total.max(1), failures));
        }
        let mut failures = Vec::new();
        let mut kept = Vec::new();
        let mut counted = Vec::new();
        for (position, index) in scope.indices.iter().enumerate() {
            match run(&scope.restrict(&[position])) {
                Ok(_) => kept.push(position),
                Err(alone) if is_shard_error(&alone) => {
                    if crate::search_phase::fails_after_statistics(&alone) {
                        let own = scope.segment_range(position);
                        counted.extend_from_slice(&scope.snapshot.segments[own]);
                    }
                    failures.push(self.shard_failure(index, alone));
                }
                Err(alone) => return Err(alone),
            }
        }
        if failures.is_empty() {
            // Every index runs alone: the error comes from merging their results.
            return Err(err);
        }
        if kept.is_empty() || !allow_partial {
            return Err(failed_phase(total, failures));
        }
        let mut restricted = scope.restrict(&kept);
        restricted.counted = counted;
        let value = run(&restricted)?;
        Ok(PartialRun {
            value,
            scope: restricted,
            kept,
            failures,
        })
    }

    /// Executes a search across `targets` using the refreshed segment snapshots.
    pub fn search(
        &self,
        targets: &[String],
        request: &SearchRequest,
    ) -> QuorixResult<EngineSearchResult> {
        let unrestricted = SecurityContext::unrestricted();
        self.search_with_security(targets, request, &unrestricted)
    }

    /// Executes a search across `targets` scoped by request [`SecurityContext`].
    pub fn search_with_security(
        &self,
        targets: &[String],
        request: &SearchRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<EngineSearchResult> {
        let (scope, sec) = self.scope_for_user(Arc::new(self.open_targets(targets)?), sec)?;
        self.search_scope(&scope, request, &sec, false)
    }

    /// Adapts `request` to the index at `position`: alias filters, derived fields, field aliases and
    /// the query rules of its mapping.
    pub(super) fn request_for_target(
        &self,
        scope: &SearchScope,
        position: usize,
        request: &SearchRequest,
        _analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
    ) -> QuorixResult<SearchRequest> {
        let mut req = request.clone();
        let (Some(name), Some(shard)) = (
            scope.indices.get(position),
            scope.snapshot.shards.get(position),
        ) else {
            return Ok(req);
        };
        req.index_name.clone_from(name);
        let filters = scope.filters_for(name);
        if !filters.is_empty() {
            req.query = wrap_query_with_alias_filters(&request.query, filters)?;
        }
        let loaded = shard.unscoped_mapping.load();
        // Derived fields are indexed as the type of their values.
        let mut derived = extract_mapped_derived_fields(&loaded);
        derived.extend(
            scope
                .request_derived
                .iter()
                .map(|(k, v)| (k.clone(), v.clone())),
        );
        derived.extend(request.derived.iter().map(|(k, v)| (k.clone(), v.clone())));
        let mapping: Arc<IndexMapping> = if derived.is_empty() {
            Arc::clone(&loaded)
        } else {
            Arc::new(mapping_with_derived_types(&loaded, &derived))
        };
        req.query = self.resolve_terms_lookups(&req.query, sec)?;
        crate::search_after_dates::convert_date_search_after(&mut req, &mapping);
        let rules = scope.rules_for(position, sec);
        req.query = rewrite_query_for_index_with_rules(&req.query, &mapping, Some(rules))?;
        self.rewrite_index_field(scope, position, &mut req.query, sec)?;
        if let Some(meta) = self.store.current_state().index_by_name(name)
            && meta.settings.number_of_shards > 1
        {
            let searched: Vec<u32> = match scope.slice_shards.get(name) {
                Some(full) => full.clone(),
                None => match scope.resolved.index_shards.get(name) {
                    Some(selected) => selected.iter().copied().collect(),
                    None => (0..meta.settings.number_of_shards).collect(),
                },
            };
            crate::routing_ops::annotate_shards(
                &mut req.query,
                crate::routing_ops::math_of(meta),
                &searched,
            );
        }
        if scope.segment_range(position).is_empty() {
            check_values_against_mapping(&req.query, &mapping, rules)?;
        }
        for clause in &mut req.rescore {
            clause.query =
                rewrite_query_for_index_with_rules(&clause.query, &mapping, Some(rules))?;
            self.rewrite_index_field(scope, position, &mut clause.query, sec)?;
        }
        if let Some((_, boost)) = request.index_boosts.iter().find(|(index, _)| index == name)
            && !matches!(req.query, Query::Hybrid(_))
        {
            req.query = Query::Bool(BoolQuery {
                must: vec![req.query],
                filter: Vec::new(),
                should: Vec::new(),
                must_not: Vec::new(),
                minimum_should_match: None,
                boost: *boost,
            });
        }
        for spec in &mut req.sort {
            if let quorix_search::SortField::Field(name) = &mut spec.field {
                let target = resolve_alias_with_rules(&mapping, name, Some(rules))?;
                if target != name.as_str() {
                    *name = target.to_owned();
                }
            }
        }
        annotate_mapped_sorts(
            &mut req.sort,
            &mapping,
            &crate::field_rules::FieldRules::from_resolved(rules),
        );
        convert_sort_missing(&mut req.sort, &mapping);
        if let Some(field) = &mut req.collapse {
            *field = resolve_alias_with_rules(&mapping, field, Some(rules))?.to_owned();
        }
        Ok(req)
    }

    /// Executes a search over the pinned segments of `scope`. Every index runs the query adapted to
    /// its own mapping. `force_shard_doc` adds the `_shard_doc` tie-breaker that point in time and
    /// scroll searches need to continue after the last hit.
    pub fn search_scope(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        sec: &SecurityContext,
        force_shard_doc: bool,
    ) -> QuorixResult<EngineSearchResult> {
        if !request.derived.is_empty() {
            let wrapped = self.with_derived_overlays(Arc::new(scope.clone()), &request.derived);
            let mut inner = request.clone();
            inner.derived.clear();
            return self.search_scope(&wrapped, &inner, sec, force_shard_doc);
        }
        let started = std::time::Instant::now();
        let cancel = current_search_cancel(request.timeout);
        let result = (|| {
            let prepared = self.prepare_search(scope, request, None, sec, cancel)?;
            self.search_scope_with_prepared(scope, request, &prepared, sec, force_shard_doc)
        })();
        let took = started.elapsed();
        let fetched = result.as_ref().is_ok_and(|r| !r.response.hits.is_empty());
        let search_pool = self.pools().pool(PoolKind::Search);
        scope.for_each_shard(|shard| {
            shard
                .stats
                .on_search(took, result.is_err(), fetched, &scope.stats_groups);
            search_pool.note_inline();
        });
        result
    }

    /// Builds per-target and per-shard-unit prepared queries once for a request, together with a
    /// single cancellation/deadline token.
    ///
    /// `main_query` and `post_filter` are rewritten independently for each target (alias filters,
    /// derived types, terms lookups, field aliases, `_index`, neural) and then resolved once per
    /// shard unit when they contain a `knn` clause. Non-k-NN targets leave `main_units`/`pf_units`
    /// untouched with no per-unit cloning. Memory reservations for resolved k-NN winners live
    /// inside `KnnResolvedQuery::mem_reservation` until this value (and any copies) drops.
    pub(crate) fn prepare_search(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        post_filter: Option<&Query>,
        sec: &SecurityContext,
        cancel: CancellationToken,
    ) -> QuorixResult<PreparedSearch> {
        let analyzers = self.analyzers_for_targets(&scope.indices);
        let group_count = scope.group_count();
        if group_count == 0 {
            return Ok(PreparedSearch {
                analyzers,
                targets: Vec::new(),
                post_filters: Vec::new(),
                main_units: Vec::new(),
                pf_units: Vec::new(),
                cancel,
            });
        }
        let target_count = scope.indices.len();
        let mut targets: Vec<SearchRequest> = Vec::with_capacity(target_count);
        let mut post_filters: Vec<Option<Query>> = Vec::with_capacity(target_count);
        let mut main_has_knn_per_target: Vec<bool> = Vec::with_capacity(target_count);
        let mut pf_has_knn_per_target: Vec<bool> = Vec::with_capacity(target_count);

        for target in 0..target_count {
            let mut req = self.request_for_target(scope, target, request, &analyzers, sec)?;
            let target_mapping = scope
                .snapshot
                .shards
                .get(target)
                .map(|s| s.unscoped_mapping.load());
            let target_rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, target);
            let target_visible = target_mapping
                .as_deref()
                .map(|m| target_rules.visible_mapping_cow(m));
            let target_analyzers = scope
                .indices
                .get(target)
                .map(|n| self.analyzers_for_index(n));
            req.query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                &req.query,
                target_visible.as_deref(),
                target_analyzers.as_deref(),
                target == 0,
            )?;
            req.counted_segments = quorix_search::CountedSegments(scope.counted.clone());
            for clause in &mut req.rescore {
                clause.query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                    &clause.query,
                    target_visible.as_deref(),
                    target_analyzers.as_deref(),
                    false,
                )?;
            }
            let main_knn = quorix_query::contains_knn(&req.query);
            main_has_knn_per_target.push(main_knn);
            if main_knn {
                // Push `hybrid.filter` and alias filters into sub-queries before k-NN rewrite so
                // hybrid sub-queries are resolved once per shard with their real filters.
                req.query = quorix_search::push_hybrid_filters(req.query);
            }

            let (rewritten_pf, pf_knn) = match post_filter {
                Some(pf) => {
                    let pf_req = SearchRequest {
                        query: pf.clone(),
                        sort: Vec::new(),
                        rescore: Vec::new(),
                        collapse: None,
                        index_boosts: Vec::new(),
                        ..request.clone()
                    };
                    let mut pf_target =
                        self.request_for_target(scope, target, &pf_req, &analyzers, sec)?;
                    pf_target.query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                        &pf_target.query,
                        target_visible.as_deref(),
                        target_analyzers.as_deref(),
                        false,
                    )?;
                    let pf_knn = quorix_query::contains_knn(&pf_target.query);
                    (Some(pf_target.query), pf_knn)
                }
                None => (None, false),
            };
            pf_has_knn_per_target.push(pf_knn);
            targets.push(req);
            post_filters.push(rewritten_pf);
        }

        let any_main_knn = main_has_knn_per_target.iter().any(|&v| v);
        let any_pf_knn = pf_has_knn_per_target.iter().any(|&v| v);
        let mut main_units = if any_main_knn {
            vec![None; group_count]
        } else {
            Vec::new()
        };
        let mut pf_units = if any_pf_knn {
            vec![None; group_count]
        } else {
            Vec::new()
        };

        if any_main_knn || any_pf_knn {
            let breakers = self.breaker_registry();
            for group in 0..group_count {
                let target = scope.group_target(group);
                let range = scope.group_segment_range(group);
                let readers: Vec<&dyn SegmentReader> = scope.snapshot.segments[range]
                    .iter()
                    .map(Arc::as_ref)
                    .collect();
                let target_index = scope.resolved.indices.get(target);
                let index_ef_search = target_index.and_then(|name| {
                    self.index_metadata_from_state(name)
                        .ok()
                        .and_then(|meta| knn_ef_search_setting(&meta.settings.extra))
                });
                let ctx = quorix_query::KnnRewriteContext {
                    segments: &readers,
                    sec,
                    analyzers: &analyzers,
                    cancel: &cancel,
                    breakers: Some(&breakers),
                    keep_explain_meta: request.explain,
                    index_ef_search,
                };
                if any_main_knn && main_has_knn_per_target[target] {
                    let resolved =
                        quorix_query::rewrite_knn_on_shard(targets[target].query.clone(), &ctx)?;
                    main_units[group] = Some(resolved);
                }
                if any_pf_knn
                    && pf_has_knn_per_target[target]
                    && let Some(pf) = post_filters[target].as_ref()
                {
                    let resolved = quorix_query::rewrite_knn_on_shard(pf.clone(), &ctx)?;
                    pf_units[group] = Some(resolved);
                }
            }
        }

        Ok(PreparedSearch {
            analyzers,
            targets,
            post_filters,
            main_units,
            pf_units,
            cancel,
        })
    }

    pub(crate) fn search_scope_with_prepared(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        prepared: &PreparedSearch,
        sec: &SecurityContext,
        force_shard_doc: bool,
    ) -> QuorixResult<EngineSearchResult> {
        scope.for_each_shard(|shard| {
            shard.search_total.fetch_add(1, Ordering::Relaxed);
        });
        let started = std::time::Instant::now();
        let (mut answer, context) = crate::request_phases::run(
            &self.request_stats,
            crate::request_phases::Phase::Query,
            || self.query_scope(scope, request, prepared, sec, force_shard_doc),
        )?;
        // Every group carries the same window.
        let (from, size) = context
            .groups
            .first()
            .map_or((0, 0), |g| (g.request.from, g.request.size));
        let page: Vec<Candidate> = answer.hits.drain(..).skip(from).take(size).collect();
        let hits = crate::request_phases::run(
            &self.request_stats,
            crate::request_phases::Phase::Fetch,
            || self.fetch_scope(scope, &context, page, sec),
        )?;
        let max_score = context
            .groups
            .first()
            .and_then(|g| g.request.shown_max_score(answer.max_score));
        let mut response = SearchResponse {
            took_ms: started.elapsed().as_millis() as u64,
            timed_out: answer.timed_out,
            total_hits: answer.total_hits,
            max_score,
            hits,
            rag_answer: None,
        };
        let mut hit_indices = Vec::with_capacity(response.hits.len());
        for hit in &mut response.hits {
            let name = scope.index_of_segment(hit.segment_index);
            name.clone_into(&mut hit.index);
            hit_indices.push(name.to_owned());
        }
        let resolved_unit_queries = context.resolved_main_queries.clone();
        Ok(EngineSearchResult {
            response,
            hit_indices,
            shards_total: self.shard_total_of(&scope.resolved),
            aggregations_json: None,
            pipeline_telemetry: None,
            profile: None,
            hit_extras: Vec::new(),
            resolved_unit_queries,
            terminated_early: None,
            omit_hit_id: false,
            suggest_json: None,
            failures: Vec::new(),
            shards_skipped: 0,
            num_reduce_phases: 1,
            shards_unavailable: 0,
        })
    }

    /// The query step over the segments of `scope`: the best hits without reading them. Whoever
    /// runs the fetch step keeps `scope` alive until then, which keeps its segments.
    pub(super) fn query_scope(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        prepared: &PreparedSearch,
        sec: &SecurityContext,
        force_shard_doc: bool,
    ) -> QuorixResult<(QueryAnswer, QueryContext)> {
        let group_count = scope.group_count();
        let mut groups = Vec::with_capacity(group_count.max(1));
        if group_count == 0 {
            groups.push(quorix_search::SearchGroup {
                segments: 0..0,
                request: request.clone(),
            });
        } else {
            let local_bases: Vec<u32> = if !scope.shard_bases.is_empty() {
                scope
                    .indices
                    .iter()
                    .map(|name| scope.shard_bases.get(name).copied().unwrap_or(0))
                    .collect()
            } else {
                let state = self.store.current_state();
                let mut acc = 0u32;
                scope
                    .indices
                    .iter()
                    .map(|name| {
                        let base = acc;
                        let units = state
                            .index_by_name(name)
                            .map_or(1, |meta| self.unit_count_for(meta));
                        acc = acc.saturating_add(units);
                        base
                    })
                    .collect()
            };
            for group in 0..group_count {
                let target = scope.group_target(group);
                let mut req = prepared.targets[target].clone();
                if prepared.main_has_knn()
                    || prepared.pf_has_knn()
                    || prepared.post_filters[target].is_some()
                {
                    req.query = prepared.hit_query(group, target);
                }
                let shard_num = scope.group_shard(group).map_or(0, |s| s.key.shard);
                req.shard_ordinal = local_bases
                    .get(target)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(shard_num);
                groups.push(quorix_search::SearchGroup {
                    segments: scope.group_segment_range(group),
                    request: req,
                });
            }
        }
        let (answer, state) = self.coordinator.query(
            &scope.snapshot.segments,
            &groups,
            &prepared.analyzers,
            sec,
            prepared.cancel.clone(),
            force_shard_doc,
        )?;
        let context = QueryContext {
            groups,
            analyzers: Arc::clone(&prepared.analyzers),
            state,
            resolved_main_queries: prepared.main_units.clone(),
            force_shard_doc,
        };
        Ok((answer, context))
    }

    /// The fetch step: reads `hits` of [`Self::query_scope`] over the same `scope`.
    pub(super) fn fetch_scope(
        &self,
        scope: &SearchScope,
        context: &QueryContext,
        hits: Vec<Candidate>,
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<SearchHitDocument>> {
        self.coordinator.fetch(
            &scope.snapshot.segments,
            &context.groups,
            &context.state,
            hits,
            &context.analyzers,
            sec,
            context.force_shard_doc,
        )
    }

    /// Explains how the query of `request` scores each `(segment_index, doc_id)` of `scope`.
    pub(crate) fn explain_search_hits(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        docs: &[(usize, u32)],
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<quorix_search::ScoreExplanation>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        if !request.derived.is_empty() {
            let wrapped = self.with_derived_overlays(Arc::new(scope.clone()), &request.derived);
            let mut inner = request.clone();
            inner.derived.clear();
            return self.explain_search_hits(&wrapped, &inner, docs, sec);
        }
        let analyzers = self.analyzers_for_targets(&scope.indices);
        let cancel = CancellationToken::new();
        let group_count = scope.group_count();
        let mut by_group: BTreeMap<usize, Vec<(usize, usize, u32)>> = BTreeMap::new();
        for (pos, &(seg_idx, doc_id)) in docs.iter().enumerate() {
            let group = (0..group_count)
                .find(|&g| scope.group_segment_range(g).contains(&seg_idx))
                .unwrap_or(0);
            by_group
                .entry(group)
                .or_default()
                .push((pos, seg_idx, doc_id));
        }
        let mut out: Vec<Option<quorix_search::ScoreExplanation>> = vec![None; docs.len()];
        let mut per_target_req: HashMap<usize, SearchRequest> = HashMap::new();
        for (group, entries) in by_group {
            let target = scope.group_target(group);
            let req = if let Some(cached) = per_target_req.get(&target) {
                cached.clone()
            } else {
                let mut req = self.request_for_target(scope, target, request, &analyzers, sec)?;
                let target_mapping = scope
                    .snapshot
                    .shards
                    .get(target)
                    .map(|s| s.unscoped_mapping.load());
                let target_rules =
                    crate::field_rules::FieldRules::for_scope_owner(scope, sec, target);
                let target_visible = target_mapping
                    .as_deref()
                    .map(|m| target_rules.visible_mapping_cow(m));
                let target_analyzers = scope
                    .indices
                    .get(target)
                    .map(|n| self.analyzers_for_index(n));
                req.query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                    &req.query,
                    target_visible.as_deref(),
                    target_analyzers.as_deref(),
                    target == 0,
                )?;
                per_target_req.insert(target, req.clone());
                req
            };
            let range = scope.group_segment_range(group);
            let seg_refs: Vec<&dyn SegmentReader> = scope.snapshot.segments[range.clone()]
                .iter()
                .map(AsRef::as_ref)
                .collect();
            let breakers = self.breaker_registry();
            let index_ef_search = scope.resolved.indices.get(target).and_then(|name| {
                self.index_metadata_from_state(name)
                    .ok()
                    .and_then(|meta| knn_ef_search_setting(&meta.settings.extra))
            });
            let rewritten_query = quorix_query::rewrite_knn_on_shard(
                req.query,
                &quorix_query::KnnRewriteContext {
                    segments: &seg_refs,
                    sec,
                    analyzers: &analyzers,
                    cancel: &cancel,
                    breakers: Some(&breakers),
                    keep_explain_meta: true,
                    index_ef_search,
                },
            )?;
            let plan = quorix_query::PreparedShardPlan::prepare_unfolded(
                &rewritten_query,
                &seg_refs,
                &seg_refs,
                sec,
                &analyzers,
                req.bm25,
            )?;
            let mut scores: Vec<Option<f32>> = vec![None; entries.len()];
            let mut windows: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
            for (local_pos, &(_, seg_idx, doc_id)) in entries.iter().enumerate() {
                let rel_seg = seg_idx - range.start;
                windows
                    .entry((rel_seg, doc_id as usize / quorix_query::MICRO_BATCH_DOCS))
                    .or_default()
                    .push(local_pos);
            }
            for ((rel_seg, window), positions) in windows {
                let Some(&segment) = seg_refs.get(rel_seg) else {
                    continue;
                };
                plan.eval_segment_window_range_public(
                    segment,
                    rel_seg,
                    window,
                    window + 1,
                    sec,
                    &analyzers,
                    &cancel,
                    true,
                    |_base_doc, mask, window_scores| {
                        for &local_pos in &positions {
                            let rel =
                                entries[local_pos].2 as usize % quorix_query::MICRO_BATCH_DOCS;
                            if mask.is_set(rel) {
                                scores[local_pos] = Some(window_scores.0[rel]);
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            let rules = scope.rules_for(target, sec);
            for ((pos, seg_idx, doc_id), score) in entries.into_iter().zip(scores) {
                out[pos] = Some(quorix_search::explain_document(
                    &plan,
                    scope.snapshot.segments[seg_idx].as_ref(),
                    doc_id,
                    score,
                    None,
                    rules,
                    &analyzers,
                ));
            }
        }
        Ok(out.into_iter().flatten().collect())
    }

    /// Collects DFS field/term needs and local statistics across all indices of `scope`.
    pub(crate) fn dfs_step(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        post_filter: Option<&Query>,
        sec: &SecurityContext,
    ) -> QuorixResult<(quorix_query::GlobalDfsStats, crate::engine_state::DfsNeeds)> {
        let mut request = request.clone();
        let mut scope = Arc::new(scope.clone());
        if !request.derived.is_empty() {
            scope = self.with_derived_overlays(scope, &request.derived);
            request.derived.clear();
        }
        if let Some(pf) = post_filter {
            request.query = Query::Bool(BoolQuery {
                must: vec![request.query.clone()],
                filter: vec![pf.clone()],
                should: Vec::new(),
                must_not: Vec::new(),
                minimum_should_match: None,
                boost: 1.0,
            });
        }
        let analyzers = self.analyzers_for_targets(&scope.indices);
        let mut fields = std::collections::BTreeSet::new();
        let mut terms = std::collections::BTreeSet::new();
        for position in 0..scope.indices.len().max(1) {
            let mut req = self.request_for_target(&scope, position, &request, &analyzers, sec)?;
            let target_mapping = scope
                .snapshot
                .shards
                .get(position)
                .map(|s| s.unscoped_mapping.load());
            let target_rules =
                crate::field_rules::FieldRules::for_scope_owner(&scope, sec, position);
            let target_visible = target_mapping
                .as_deref()
                .map(|m| target_rules.visible_mapping_cow(m));
            req.query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                &req.query,
                target_visible.as_deref(),
                scope
                    .indices
                    .get(position)
                    .map(|n| self.analyzers_for_index(n))
                    .as_deref(),
                false,
            )?;
            let range = scope.segment_range(position);
            let (group_fields, group_terms) = self.coordinator.collect_dfs_needs(
                &scope.snapshot.segments[range],
                &req,
                &analyzers,
                sec,
            )?;
            fields.extend(group_fields);
            terms.extend(group_terms);
        }
        let field_list: Vec<String> = fields.into_iter().collect();
        let term_list: Vec<(String, Vec<u8>)> = terms.into_iter().collect();
        let seg_refs: Vec<&dyn SegmentReader> =
            scope.snapshot.segments.iter().map(Arc::as_ref).collect();
        let stats = quorix_query::GlobalDfsStats::collect_from_segments(
            &seg_refs,
            sec,
            &field_list,
            &term_list,
            true,
        )?;
        Ok((
            stats,
            crate::engine_state::DfsNeeds {
                fields: field_list,
                terms: term_list,
            },
        ))
    }

    /// Collects local statistics only for the requested `needs` without adding `max_doc` or
    /// `root_doc_count` (used for the follow-up DFS fill round).
    pub(crate) fn dfs_fill_step(
        &self,
        scope: &SearchScope,
        needs: &crate::engine_state::DfsNeeds,
        sec: &SecurityContext,
    ) -> QuorixResult<quorix_query::GlobalDfsStats> {
        let seg_refs: Vec<&dyn SegmentReader> =
            scope.snapshot.segments.iter().map(Arc::as_ref).collect();
        quorix_query::GlobalDfsStats::collect_from_segments(
            &seg_refs,
            sec,
            &needs.fields,
            &needs.terms,
            false,
        )
    }

    /// The query step of a search that another node received: like
    /// [`Self::search_scope_with_aggs`] without aggregations and without reading the hits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn query_step(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        prepared: &PreparedSearch,
        sec: &SecurityContext,
        several: bool,
        scroll: bool,
        hybrid_fetch_depth: Option<usize>,
    ) -> QuorixResult<QueryStepRun> {
        let scope = Arc::new(scope.clone());
        scope.for_each_shard(|shard| {
            shard.search_total.fetch_add(1, Ordering::Relaxed);
        });
        let started = std::time::Instant::now();
        if let Some(fetch_depth) = hybrid_fetch_depth {
            let group_count = scope.group_count();
            let mut groups = Vec::with_capacity(group_count.max(1));
            if group_count == 0 {
                groups.push(quorix_search::SearchGroup {
                    segments: 0..0,
                    request: request.clone(),
                });
            } else {
                for group in 0..group_count {
                    let target = scope.group_target(group);
                    let mut req = prepared.targets[target].clone();
                    req.query = prepared.hit_query(group, target);
                    groups.push(quorix_search::SearchGroup {
                        segments: scope.group_segment_range(group),
                        request: req,
                    });
                }
            }
            let result = self.coordinator.query_hybrid(
                &scope.snapshot.segments,
                &groups,
                &prepared.analyzers,
                sec,
                prepared.cancel.clone(),
                fetch_depth,
            );
            let took = started.elapsed();
            let search_pool = self.pools().pool(PoolKind::Search);
            scope.for_each_shard(|shard| {
                shard
                    .stats
                    .on_search(took, result.is_err(), false, &scope.stats_groups);
                search_pool.note_inline();
            });
            let (mut candidates, subqueries, state) = result?;
            if several && let [group] = groups.as_slice() {
                quorix_search::unscale_candidates(&mut candidates, &group.request);
            }
            let mut candidate_groups: Vec<Option<Vec<u8>>> = vec![None; candidates.len()];
            for (idx, cand) in candidates.iter().enumerate() {
                let g = cand.doc.group as usize;
                let field = groups
                    .get(g)
                    .and_then(|grp| grp.request.collapse.as_deref());
                if let Some(field) = field {
                    candidate_groups[idx] = Some(quorix_search::collapse_group(
                        &scope.snapshot.segments,
                        &cand.doc,
                        field,
                        sec,
                    )?);
                }
            }
            let mut seen_meta: hashbrown::HashSet<u32> =
                hashbrown::HashSet::with_capacity(candidates.len());
            let hybrid_subqueries = subqueries
                .into_iter()
                .map(|list| {
                    list.into_iter()
                        .map(|h| {
                            let (sort, group) = if seen_meta.insert(h.candidate) {
                                let cand = candidates.get(h.candidate as usize);
                                (
                                    cand.map(|c| c.sort_keys.iter().map(Into::into).collect())
                                        .unwrap_or_default(),
                                    candidate_groups
                                        .get(h.candidate as usize)
                                        .and_then(Clone::clone),
                                )
                            } else {
                                (Vec::new(), None)
                            };
                            crate::engine_state::HybridSubHit {
                                index: scope
                                    .indices
                                    .get(scope.group_target(h.group as usize))
                                    .cloned()
                                    .unwrap_or_default(),
                                shard: scope
                                    .group_shard(h.group as usize)
                                    .map_or(0, |s| s.key.shard),
                                score: h.score.to_bits(),
                                candidate: h.candidate,
                                sort,
                                group,
                            }
                        })
                        .collect()
                })
                .collect();
            let hybrid_total_hits = state.hybrid_total_hits().unwrap_or(TotalHits {
                value: 0,
                relation: TotalHitsRelation::Eq,
            });
            let context = QueryContext {
                groups,
                analyzers: Arc::clone(&prepared.analyzers),
                state,
                resolved_main_queries: prepared.main_units.clone(),
                force_shard_doc: scroll,
            };
            return Ok(QueryStepRun {
                scope,
                context,
                candidates,
                hits: Vec::new(),
                total_hits: hybrid_total_hits,
                max_score: None,
                timed_out: false,
                positions: Vec::new(),
                hybrid_subqueries: Some(hybrid_subqueries),
            });
        }
        let result = self.query_scope(&scope, request, prepared, sec, scroll);
        let took = started.elapsed();
        let search_pool = self.pools().pool(PoolKind::Search);
        scope.for_each_shard(|shard| {
            shard
                .stats
                .on_search(took, result.is_err(), false, &scope.stats_groups);
            search_pool.note_inline();
        });
        let (mut answer, context) = result?;
        // Taken before the values are changed for showing: the segments compare these.
        let positions = if scroll {
            answer.hits.iter().map(|h| h.sort_keys.clone()).collect()
        } else {
            Vec::new()
        };
        // With one index here the query step does not know that the search has several.
        if several && let [group] = context.groups.as_slice() {
            quorix_search::unscale_candidates(&mut answer.hits, &group.request);
        }
        let mut hits = Vec::with_capacity(answer.hits.len());
        for hit in &answer.hits {
            let group = hit.doc.group as usize;
            let field = context
                .groups
                .get(group)
                .and_then(|g| g.request.collapse.as_deref());
            let value = match field {
                Some(field) => Some(quorix_search::collapse_group(
                    &scope.snapshot.segments,
                    &hit.doc,
                    field,
                    sec,
                )?),
                None => None,
            };
            hits.push(crate::engine_state::WireHit {
                index: scope
                    .indices
                    .get(scope.group_target(group))
                    .cloned()
                    .unwrap_or_default(),
                shard: scope.group_shard(group).map_or(0, |s| s.key.shard),
                score: hit.score.to_bits(),
                sort: hit.sort_keys.iter().map(Into::into).collect(),
                group: value,
            });
        }
        let max_score = context
            .groups
            .first()
            .and_then(|g| g.request.shown_max_score(answer.max_score));
        Ok(QueryStepRun {
            scope,
            context,
            candidates: answer.hits,
            hits,
            total_hits: answer.total_hits,
            max_score,
            timed_out: answer.timed_out,
            positions,
            hybrid_subqueries: None,
        })
    }

    /// Reads hits of a [`Self::query_step`], in the order given.
    pub(crate) fn fetch_step(
        &self,
        scope: &SearchScope,
        context: &QueryContext,
        page: Vec<Candidate>,
        sec: &SecurityContext,
    ) -> QuorixResult<EngineSearchResult> {
        let mut hits = self.fetch_scope(scope, context, page, sec)?;
        let mut hit_indices = Vec::with_capacity(hits.len());
        for hit in &mut hits {
            let name = scope.index_of_segment(hit.segment_index);
            name.clone_into(&mut hit.index);
            hit_indices.push(name.to_owned());
        }
        Ok(EngineSearchResult {
            response: SearchResponse {
                took_ms: 0,
                timed_out: false,
                total_hits: TotalHits {
                    value: 0,
                    relation: TotalHitsRelation::Eq,
                },
                max_score: None,
                hits,
                rag_answer: None,
            },
            hit_indices,
            shards_total: self.shard_total_of(&scope.resolved),
            aggregations_json: None,
            pipeline_telemetry: None,
            profile: None,
            hit_extras: Vec::new(),
            resolved_unit_queries: context.resolved_main_queries.clone(),
            terminated_early: None,
            omit_hit_id: false,
            suggest_json: None,
            failures: Vec::new(),
            shards_skipped: 0,
            num_reduce_phases: 1,
            shards_unavailable: 0,
        })
    }

    /// Runs aggregations over `scope`: on split scopes with partial-aggregation support, each
    /// shard unit collects its own `shard_size` partial state before reducing and finalizing.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_scope_aggs(
        &self,
        scope: &SearchScope,
        tree: &quorix_agg::AggTree,
        sec: &SecurityContext,
        breakers: &CircuitBreakerRegistry,
        cancel: Option<&CancellationToken>,
        analyzers: &AnalyzerRegistry,
        matches: Option<&quorix_agg::MatchSource>,
        score_of: impl Fn(usize, u32) -> f32 + Sync,
    ) -> QuorixResult<BTreeMap<String, quorix_agg::AggResult>> {
        let TargetSnapshot {
            segments,
            owners,
            shards,
            ..
        } = scope.snapshot.as_ref();
        if (scope.has_unit_groups() || scope.indices.len() > 1)
            && quorix_agg::supports_partial(tree).is_ok()
        {
            let unit_grouping = scope
                .has_unit_groups()
                .then(|| scope.unit_owners_and_names());
            let (agg_owners, agg_names): (&[usize], &[String]) = match &unit_grouping {
                Some((unit_owners, unit_names)) => (unit_owners.as_slice(), unit_names.as_slice()),
                None => (owners.as_slice(), scope.indices.as_slice()),
            };
            let partial = quorix_agg::execute_partial_with_analyzers(
                tree,
                segments,
                sec,
                Some(breakers),
                cancel,
                Some(analyzers),
                agg_owners,
                agg_names,
                matches,
                score_of,
            )?;
            let declared = declared_fields(self, scope, shards, sec);
            let declared = (!declared.is_empty()).then_some(&declared);
            return quorix_agg::finalize(partial, tree, Some(breakers), declared);
        }
        if scope.indices.len() > 1 || quorix_agg::needs_index_names(tree) {
            return quorix_agg::execute_aggs_per_index_with_analyzers(
                tree,
                segments,
                sec,
                Some(breakers),
                cancel,
                Some(analyzers),
                owners,
                &scope.indices,
                matches,
                score_of,
            );
        }
        match matches {
            Some(match_source) => quorix_agg::execute_aggs_with_matches_and_scores_and_analyzers(
                tree,
                segments,
                sec,
                Some(breakers),
                cancel,
                Some(analyzers),
                match_source,
                score_of,
            ),
            None => quorix_agg::star_tree::execute_aggs_with_star_tree_stats_cancel_and_analyzers(
                tree,
                segments,
                sec,
                Some(breakers),
                cancel,
                Some(analyzers),
            )
            .map(|(results, _)| results),
        }
    }

    /// Executes a search over `scope` with optional aggregations and `post_filter`, enforcing
    /// `search.max_buckets` and request/aggregation circuit breaker accounting.
    ///
    /// `post_filter` filters returned hits only: aggregations run over the documents matched by
    /// `request.query` (plus any alias filters).
    #[allow(clippy::too_many_arguments)]
    pub fn search_scope_with_aggs(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        aggs: Option<&quorix_agg::AggTree>,
        post_filter: Option<&Query>,
        terminate_after: Option<u64>,
        sec: &SecurityContext,
        force_shard_doc: bool,
    ) -> QuorixResult<EngineSearchResult> {
        if !request.derived.is_empty() {
            let wrapped = self.with_derived_overlays(Arc::new(scope.clone()), &request.derived);
            let mut inner = request.clone();
            inner.derived.clear();
            return self.search_scope_with_aggs(
                &wrapped,
                &inner,
                aggs,
                post_filter,
                terminate_after,
                sec,
                force_shard_doc,
            );
        }
        let resolved = &scope.resolved;
        let TargetSnapshot {
            segments,
            owners,
            shards,
            del_gens,
            ..
        } = scope.snapshot.as_ref();
        let max_buckets = self.max_buckets();
        if let Some(tree) = aggs
            && !tree.is_empty()
        {
            let declared = declared_bucket_count(tree);
            if declared > max_buckets {
                return Err(too_many_buckets_error(max_buckets, declared));
            }
        }
        let cancel = current_search_cancel(request.timeout);
        let prepared = self.prepare_search(scope, request, post_filter, sec, cancel)?;
        // Fast path for filtered `size: 0` aggregation queries with no `post_filter`:
        // evaluate segment queries ONCE, derive `total_hits` directly, and only collect
        // per-doc scores when the aggregation tree actually consumes scores.
        if let Some(tree) = aggs
            && !tree.is_empty()
            && request.size == 0
            && post_filter.is_none()
        {
            let started = Instant::now();
            let breakers = self.breaker_registry();
            let tree = &self.agg_tree_of_scope(scope, tree, &request.derived, sec)?;
            let needs_scores = request.min_score.is_some() || agg_tree_needs_scores(tree);
            let all_match_all = prepared.all_match_all(needs_scores);

            let mut total_matched = 0u64;
            let agg_results = if segments.is_empty() {
                quorix_agg::execute_aggs_without_documents(
                    tree,
                    sec,
                    Some(&breakers),
                    &resolved.indices,
                    &declared_fields(self, scope, shards, sec),
                )?
            } else if all_match_all && !resolved.has_any_filter() && request.min_score.is_none() {
                for segment in segments {
                    total_matched = total_matched.saturating_add(u64::from(
                        quorix_common::BitsetView::count_ones(&segment.effective_live_docs(sec)),
                    ));
                }
                let results = self.execute_scope_aggs(
                    scope,
                    tree,
                    sec,
                    &breakers,
                    Some(&prepared.cancel),
                    &prepared.analyzers,
                    None,
                    |_, _| 1.0,
                )?;
                enforce_returned_bucket_limit(&results, max_buckets)?;
                results
            } else {
                let (per_seg_docs, per_seg_scores) = self.eval_prepared_filter_docs(
                    scope,
                    &prepared,
                    segments,
                    del_gens,
                    owners,
                    sec,
                    needs_scores,
                    request.min_score,
                )?;
                for (matches, segment) in per_seg_docs.iter().zip(segments.iter()) {
                    total_matched = total_matched
                        .saturating_add(matches.count_live(&segment.effective_live_docs(sec)));
                }
                let match_source = quorix_agg::MatchSource::new(per_seg_docs);

                let score_of = |seg_idx: usize, doc_id: u32| -> f32 {
                    if !needs_scores {
                        return 0.0;
                    }
                    per_seg_scores
                        .get(seg_idx)
                        .and_then(|m| m.get(&doc_id).copied())
                        .unwrap_or(0.0)
                };
                let results = self.execute_scope_aggs(
                    scope,
                    tree,
                    sec,
                    &breakers,
                    Some(&prepared.cancel),
                    &prepared.analyzers,
                    Some(&match_source),
                    score_of,
                )?;
                enforce_returned_bucket_limit(&results, max_buckets)?;
                results
            };

            let (total_value, total_relation) = match request.track_total_hits {
                quorix_query::TrackTotalHits::Accurate => (total_matched, TotalHitsRelation::Eq),
                quorix_query::TrackTotalHits::Count(limit) if total_matched > limit => {
                    (limit, TotalHitsRelation::Gte)
                }
                quorix_query::TrackTotalHits::Count(_) => (total_matched, TotalHitsRelation::Eq),
            };
            let json = quorix_agg::format_aggregations_json_with_meta(&agg_results, tree).map_err(
                |err| QuorixError::Internal {
                    reason: format!("failed to serialize aggregations response: {err}"),
                    caused_by: None,
                },
            )?;
            let mut result = EngineSearchResult {
                response: SearchResponse {
                    took_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                    timed_out: false,
                    total_hits: TotalHits {
                        value: total_value,
                        relation: total_relation,
                    },
                    max_score: None,
                    hits: Vec::new(),
                    rag_answer: None,
                },
                hit_indices: Vec::new(),
                shards_total: self.shard_total_of(resolved),
                aggregations_json: Some(json),
                pipeline_telemetry: None,
                profile: None,
                hit_extras: Vec::new(),
                resolved_unit_queries: prepared.main_units.clone(),
                terminated_early: None,
                omit_hit_id: false,
                suggest_json: None,
                failures: Vec::new(),
                shards_skipped: 0,
                num_reduce_phases: 1,
                shards_unavailable: 0,
            };
            if let Some(limit) = terminate_after.filter(|&l| l > 0) {
                self.apply_terminate_after(
                    scope,
                    request,
                    &prepared,
                    limit,
                    &mut result,
                    sec,
                    force_shard_doc,
                )?;
            }
            return Ok(result);
        }

        let started = std::time::Instant::now();
        let res = self.search_scope_with_prepared(scope, request, &prepared, sec, force_shard_doc);
        let took = started.elapsed();
        let fetched = res.as_ref().is_ok_and(|r| !r.response.hits.is_empty());
        let search_pool = self.pools().pool(PoolKind::Search);
        scope.for_each_shard(|shard| {
            shard
                .stats
                .on_search(took, res.is_err(), fetched, &scope.stats_groups);
            search_pool.note_inline();
        });
        let mut result = res?;

        if let Some(tree) = aggs
            && !tree.is_empty()
        {
            let breakers = self.breaker_registry();
            let tree = &self.agg_tree_of_scope(scope, tree, &request.derived, sec)?;
            let needs_scores = request.min_score.is_some() || agg_tree_needs_scores(tree);

            let merged_derived = request.derived.clone();
            let has_derived_agg = !merged_derived.is_empty()
                && tree.aggs.values().any(|spec| {
                    matches!(
                        &spec.kind,
                        quorix_agg::AggKind::Metric(m)
                            if merged_derived.contains_key(m.primary_field())
                    )
                });
            let all_match_all = prepared.all_match_all(needs_scores);

            let mut derived_per_seg_docs: Option<Vec<Vec<u32>>> = None;
            let agg_results = if segments.is_empty() {
                quorix_agg::execute_aggs_without_documents(
                    tree,
                    sec,
                    Some(&breakers),
                    &resolved.indices,
                    &declared_fields(self, scope, shards, sec),
                )?
            } else if all_match_all
                && !resolved.has_any_filter()
                && !has_derived_agg
                && request.min_score.is_none()
            {
                let results = self.execute_scope_aggs(
                    scope,
                    tree,
                    sec,
                    &breakers,
                    Some(&prepared.cancel),
                    &prepared.analyzers,
                    None,
                    |_, _| 1.0,
                )?;
                enforce_returned_bucket_limit(&results, max_buckets)?;
                results
            } else {
                let (per_seg_docs, per_seg_scores) = self.eval_prepared_filter_docs(
                    scope,
                    &prepared,
                    segments,
                    del_gens,
                    owners,
                    sec,
                    needs_scores,
                    request.min_score,
                )?;
                if has_derived_agg {
                    derived_per_seg_docs = Some(
                        per_seg_docs
                            .iter()
                            .zip(segments.iter())
                            .map(|(m, segment)| {
                                let live = segment.effective_live_docs(sec);
                                if m.is_all() {
                                    (0..live.max_doc()).filter(|&d| live.is_live(d)).collect()
                                } else {
                                    m.doc_ids(live.max_doc()).into_owned()
                                }
                            })
                            .collect(),
                    );
                }
                let match_source = quorix_agg::MatchSource::new(per_seg_docs);

                let score_of = |seg_idx: usize, doc_id: u32| -> f32 {
                    if !needs_scores {
                        return 0.0;
                    }
                    per_seg_scores
                        .get(seg_idx)
                        .and_then(|m| m.get(&doc_id).copied())
                        .unwrap_or(0.0)
                };
                let results = self.execute_scope_aggs(
                    scope,
                    tree,
                    sec,
                    &breakers,
                    Some(&prepared.cancel),
                    &prepared.analyzers,
                    Some(&match_source),
                    score_of,
                )?;
                enforce_returned_bucket_limit(&results, max_buckets)?;
                results
            };

            let mut json = quorix_agg::format_aggregations_json_with_meta(&agg_results, tree)
                .map_err(|err| QuorixError::Internal {
                    reason: format!("failed to serialize aggregations response: {err}"),
                    caused_by: None,
                })?;
            if has_derived_agg
                && let Some(ref per_seg_docs) = derived_per_seg_docs
                && let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&json)
                && let Some(obj) = val.as_object_mut()
            {
                for (agg_name, agg_spec) in &tree.aggs {
                    let quorix_agg::AggKind::Metric(metric) = &agg_spec.kind else {
                        continue;
                    };
                    let field_name = metric.primary_field();
                    let Some(derived_spec) = merged_derived.get(field_name) else {
                        continue;
                    };
                    let mut total_count = 0u64;
                    let mut total_sum = 0.0f64;
                    let mut total_min: Option<f64> = None;
                    let mut total_max: Option<f64> = None;
                    for (seg_idx, seg) in segments.iter().enumerate() {
                        let Some(docs) = per_seg_docs.get(seg_idx) else {
                            continue;
                        };
                        if docs.is_empty() {
                            continue;
                        }
                        if let Ok(stats) = quorix_search::derived::agg_derived_stats(
                            seg.as_ref(),
                            docs,
                            field_name,
                            derived_spec,
                            sec,
                        ) {
                            total_count += stats.count;
                            total_sum += stats.sum;
                            if let Some(mn) = stats.min {
                                total_min = Some(total_min.map_or(mn, |c| c.min(mn)));
                            }
                            if let Some(mx) = stats.max {
                                total_max = Some(total_max.map_or(mx, |c| c.max(mx)));
                            }
                        }
                    }
                    let avg = (total_count > 0).then(|| total_sum / (total_count as f64));
                    let replacement = match metric {
                        quorix_agg::MetricAggSpec::Avg(_) => {
                            Some(serde_json::json!({ "value": avg }))
                        }
                        quorix_agg::MetricAggSpec::Sum(_) => {
                            Some(serde_json::json!({ "value": total_sum }))
                        }
                        quorix_agg::MetricAggSpec::Min(_) => {
                            Some(serde_json::json!({ "value": total_min }))
                        }
                        quorix_agg::MetricAggSpec::Max(_) => {
                            Some(serde_json::json!({ "value": total_max }))
                        }
                        quorix_agg::MetricAggSpec::ValueCount(_) => {
                            Some(serde_json::json!({ "value": total_count }))
                        }
                        quorix_agg::MetricAggSpec::Stats(_) => Some(serde_json::json!({
                            "count": total_count,
                            "min": total_min,
                            "max": total_max,
                            "avg": avg,
                            "sum": total_sum
                        })),
                        _ => None,
                    };
                    if let Some(rep) = replacement {
                        obj.insert(agg_name.clone(), rep);
                    }
                }
                json = quorix_agg::write_in_order_of(&json, &val).unwrap_or(json);
            }
            result.aggregations_json = Some(json);
        }

        if let Some(limit) = terminate_after.filter(|&l| l > 0) {
            self.apply_terminate_after(
                scope,
                request,
                &prepared,
                limit,
                &mut result,
                sec,
                force_shard_doc,
            )?;
        }

        Ok(result)
    }

    /// Populates `hit_extras[idx]["_ignored"]` for any returned hit whose segment stores
    /// `_ignored` doc values. Fast-exits in O(1) per index when `_ignored` is absent.
    pub fn populate_ignored_metadata(
        &self,
        scope: &SearchScope,
        result: &mut EngineSearchResult,
        sec: &SecurityContext,
    ) {
        for (pos, hit) in result.response.hits.iter().enumerate() {
            let Some(segment) = scope.snapshot.segments.get(hit.segment_index) else {
                continue;
            };
            let Some(fid) = segment.field_id_by_name("_ignored", sec) else {
                continue;
            };
            let Some(Ok(terms)) = segment
                .doc_values(fid, sec)
                .map(|dv| dv.doc_terms(hit.doc_id))
            else {
                continue;
            };
            let ignored: Vec<serde_json::Value> = terms
                .into_iter()
                .filter_map(|b| String::from_utf8(b).ok())
                .map(serde_json::Value::String)
                .collect();
            if ignored.is_empty() {
                continue;
            }
            if result.hit_extras.len() <= pos {
                result.hit_extras.resize_with(pos + 1, || None);
            }
            result.hit_extras[pos]
                .get_or_insert_with(serde_json::Map::new)
                .insert("_ignored".to_owned(), serde_json::Value::Array(ignored));
        }
    }

    /// Version, sequence number and primary term of a hit, read from the searched segment.
    #[must_use]
    pub fn hit_version(
        &self,
        scope: &SearchScope,
        hit: &quorix_search::SearchHitDocument,
        sec: &SecurityContext,
    ) -> Option<quorix_index::IdEntry> {
        scope
            .snapshot
            .segments
            .get(hit.segment_index)?
            .id_primary_index(sec)
            .lookup(&hit.id)
    }

    /// Populates `hit_extras[idx]["matched_queries"]` for named sub-queries (`_name`).
    pub fn populate_matched_queries(
        &self,
        scope: &SearchScope,
        named_queries: &[(String, Query)],
        with_scores: bool,
        result: &mut EngineSearchResult,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        if named_queries.is_empty() || result.response.hits.is_empty() {
            return Ok(());
        }
        let analyzers = self.analyzers_for_targets(&scope.indices);
        let mut matched_per_hit: Vec<Vec<(String, f32)>> =
            vec![Vec::new(); result.response.hits.len()];
        let group_count = scope.group_count();
        let mut by_group: std::collections::BTreeMap<usize, Vec<(usize, usize, u32)>> =
            std::collections::BTreeMap::new();
        for (pos, hit) in result.response.hits.iter().enumerate() {
            let group = (0..group_count)
                .find(|&g| scope.group_segment_range(g).contains(&hit.segment_index))
                .unwrap_or(0);
            by_group
                .entry(group)
                .or_default()
                .push((pos, hit.segment_index, hit.doc_id));
        }
        let mut target_queries: Vec<Option<Vec<(String, Query)>>> = vec![None; scope.indices.len()];
        for (group_idx, group) in by_group {
            let target = scope.group_target(group_idx);
            let Some(shard) = scope.snapshot.shards.get(target) else {
                continue;
            };
            if target_queries[target].is_none() {
                let mapping = shard.unscoped_mapping.load();
                let target_analyzers = scope
                    .indices
                    .get(target)
                    .map(|n| self.analyzers_for_index(n));
                let mut prepared = Vec::with_capacity(named_queries.len());
                let rules = scope.rules_for(target, sec);
                let visible =
                    crate::field_rules::FieldRules::from_resolved(rules).visible_mapping(&mapping);
                for (name, query) in named_queries {
                    let query = self.resolve_terms_lookups(query, sec)?;
                    let mut query =
                        rewrite_query_for_index_with_rules(&query, &mapping, Some(rules))?;
                    self.rewrite_index_field(scope, target, &mut query, sec)?;
                    let query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                        &query,
                        Some(visible.as_mapping()),
                        target_analyzers.as_deref(),
                        false,
                    )?;
                    prepared.push((name.clone(), query));
                }
                target_queries[target] = Some(prepared);
            }
            let Some(prepared) = target_queries[target].as_deref() else {
                continue;
            };
            let range = scope.group_segment_range(group_idx);
            let docs: Vec<(usize, u32)> = group
                .iter()
                .map(|&(_, segment, doc_id)| (segment - range.start, doc_id))
                .collect();
            for (name, query) in prepared {
                let scores = self.coordinator.score_docs(
                    &scope.snapshot.segments[range.clone()],
                    query,
                    &docs,
                    &analyzers,
                    sec,
                    CancellationToken::new(),
                )?;
                for (&(pos, _, _), score) in group.iter().zip(scores) {
                    if let Some(score) = score {
                        matched_per_hit[pos].push((name.clone(), score));
                    }
                }
            }
        }
        for (idx, names) in matched_per_hit.into_iter().enumerate() {
            if names.is_empty() {
                continue;
            }
            if result.hit_extras.len() <= idx {
                result.hit_extras.resize_with(idx + 1, || None);
            }
            let map = result.hit_extras[idx].get_or_insert_with(serde_json::Map::new);
            map.insert(
                "matched_queries".to_owned(),
                if with_scores {
                    serde_json::Value::Object(
                        names
                            .into_iter()
                            .map(|(name, score)| {
                                // The shortest text of the 32-bit score, as OpenSearch prints it.
                                let number = score
                                    .to_string()
                                    .parse::<f64>()
                                    .ok()
                                    .and_then(serde_json::Number::from_f64)
                                    .map_or(serde_json::Value::Null, serde_json::Value::Number);
                                (name, number)
                            })
                            .collect(),
                    )
                } else {
                    serde_json::Value::Array(
                        names
                            .into_iter()
                            .map(|(name, _)| serde_json::Value::String(name))
                            .collect(),
                    )
                },
            );
        }
        Ok(())
    }

    /// Executes `_count` across `targets`.
    pub fn count(
        &self,
        targets: &[String],
        request: &CountRequest,
    ) -> QuorixResult<EngineCountResult> {
        let unrestricted = SecurityContext::unrestricted();
        self.count_with_security(targets, request, &unrestricted)
    }

    /// Executes `_count` across `targets` scoped by request [`SecurityContext`].
    pub fn count_with_security(
        &self,
        targets: &[String],
        request: &CountRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<EngineCountResult> {
        let (scope, sec) = self.scope_for_user(Arc::new(self.open_targets(targets)?), sec)?;
        self.count_scope(&scope, request, &sec)
    }

    /// Executes `_count` over `scope`; every index counts with the query adapted to its mapping.
    /// A failing index fails the count.
    pub fn count_scope(
        &self,
        scope: &SearchScope,
        request: &CountRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<EngineCountResult> {
        self.count_scope_partial(scope, request, sec, false)
    }

    /// Like [`Self::count_scope`]; with `allow_partial` the documents of the indices that run
    /// are counted and the others are listed as failures, unless all of them fail.
    pub fn count_scope_partial(
        &self,
        scope: &SearchScope,
        request: &CountRequest,
        sec: &SecurityContext,
        allow_partial: bool,
    ) -> QuorixResult<EngineCountResult> {
        let analyzers = self.analyzers_for_targets(&scope.indices);
        let mut response = CountResponse {
            count: 0,
            timed_out: false,
        };
        self.require_embedding_provider_for_scope(scope, &request.query)?;
        let mut failures = Vec::new();
        let allow_expensive = self.allow_expensive_queries();
        let group_count = scope.group_count();
        let mut per_target_req: HashMap<usize, CountRequest> = HashMap::new();
        for group in 0..group_count {
            let position = scope.group_target(group);
            let Some(shard) = scope.group_shard(group) else {
                continue;
            };
            let shard_num = shard.key.shard;
            shard.search_total.fetch_add(1, Ordering::Relaxed);
            let range = scope.group_segment_range(group);
            let part = (|| {
                if let std::collections::hash_map::Entry::Vacant(entry) =
                    per_target_req.entry(position)
                {
                    let limits =
                        crate::search_limits::Limits::of(self, std::slice::from_ref(&shard.name));
                    crate::search_limits::check_query(&request.query, &limits)?;
                    if !allow_expensive {
                        let index = std::slice::from_ref(&shard.name);
                        let string_field = |field: &str| self.field_kind_sec(index, field, sec);
                        crate::search_limits::check_expensive(&request.query, &string_field)
                            .map_err(QuorixError::query_creation_failed)?;
                    }
                    let mapping = shard.unscoped_mapping.load();
                    let mut req = request.clone();
                    if !allow_expensive {
                        crate::search_limits::forbid_expensive_query_strings(&mut req.query);
                    }
                    if let Some(name) = scope.indices.get(position) {
                        let filters = scope.filters_for(name);
                        if !filters.is_empty() {
                            req.query = wrap_query_with_alias_filters(&req.query, filters)?;
                        }
                    }
                    let rules = scope.rules_for(position, sec);
                    req.query = self.resolve_terms_lookups(&req.query, sec)?;
                    req.query =
                        rewrite_query_for_index_with_rules(&req.query, &mapping, Some(rules))?;
                    self.rewrite_index_field(scope, position, &mut req.query, sec)?;
                    if scope.segment_range(position).is_empty() {
                        check_values_against_mapping(&req.query, &mapping, rules)?;
                    }
                    req.query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                        &req.query,
                        Some(&mapping),
                        Some(&self.analyzers_for_index(&shard.name)),
                        position == 0,
                    )?;
                    entry.insert(req);
                }
                let req = &per_target_req[&position];
                self.coordinator.count(
                    &scope.snapshot.segments[range],
                    req,
                    &analyzers,
                    sec,
                    CancellationToken::new(),
                )
            })();
            match part {
                Ok(part) => {
                    response.count = response.count.saturating_add(part.count);
                    response.timed_out |= part.timed_out;
                }
                Err(err) if is_shard_error(&err) => {
                    if scope.has_unit_groups() {
                        failures.push(self.unit_failure(&shard.name, shard_num, err));
                    } else {
                        failures.push(self.shard_failure(&shard.name, err));
                    }
                }
                Err(err) => return Err(err),
            }
        }
        let total = group_count;
        if !failures.is_empty() && (failures.len() == total || !allow_partial) {
            return Err(failed_phase(total, failures));
        }
        Ok(EngineCountResult {
            response,
            shards_total: self.shard_total_of(&scope.resolved),
            failures,
            terminated_early: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_term_range_queries_hit_real_flushed_segments() {
        let engine = engine();
        for (id, src) in [
            (
                "1",
                r#"{"title":"quick brown fox","tag":"animal","price":10,"ok":true}"#,
            ),
            (
                "2",
                r#"{"title":"lazy dog","tag":"animal","price":20,"ok":false}"#,
            ),
            (
                "3",
                r#"{"title":"quick car","tag":"vehicle","price":30,"ok":true}"#,
            ),
        ] {
            engine
                .index_doc("q", Some(id), src.as_bytes(), &WriteOptions::default())
                .expect("index");
        }
        engine.refresh_index("q").expect("refresh");
        let targets = vec!["q".to_owned()];
        let count = |dsl: &str| {
            let req = SearchRequest::new("q", parse_query_dsl(dsl).expect("dsl"));
            engine
                .search(&targets, &req)
                .expect("search")
                .response
                .total_hits
                .value
        };
        assert_eq!(count(r#"{"match":{"title":"quick"}}"#), 2);
        assert_eq!(count(r#"{"term":{"tag.keyword":"vehicle"}}"#), 1);
        assert_eq!(count(r#"{"range":{"price":{"gte":15}}}"#), 2);
        assert_eq!(count(r#"{"term":{"ok":true}}"#), 2);
        let stats = engine.index_stats("q").expect("stats");
        assert_eq!((stats.docs_count, stats.segments_count), (3, 1));
    }
}
