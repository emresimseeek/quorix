//! Aggregations of the query step: what the documents of this node know, for the node that puts
//! the parts of all nodes together.

use super::*;

/// What the aggregations of one node found.
pub(crate) struct PartialAggsRun {
    pub(crate) aggs: quorix_agg::PartialAggs,
    /// Documents that match the query.
    pub(crate) total: u64,
    /// The date and boolean fields when there is no document that could tell them.
    pub(crate) declared: Option<quorix_agg::DeclaredFields>,
}

impl SingleNodeEngine {
    /// The partial results of `tree` over the documents that match the query of `request`, by
    /// the rules of [`Self::search_scope_with_aggs`].
    pub(crate) fn partial_aggs(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        tree: &quorix_agg::AggTree,
        sec: &SecurityContext,
    ) -> QuorixResult<PartialAggsRun> {
        if !request.derived.is_empty() {
            let wrapped = self.with_derived_overlays(Arc::new(scope.clone()), &request.derived);
            let mut inner = request.clone();
            inner.derived.clear();
            return self.partial_aggs(&wrapped, &inner, tree, sec);
        }
        let max_buckets = self.max_buckets();
        let asked = declared_bucket_count(tree);
        if asked > max_buckets {
            return Err(too_many_buckets_error(max_buckets, asked));
        }
        let resolved = &scope.resolved;
        let TargetSnapshot {
            segments,
            owners,
            shards,
            del_gens,
            ..
        } = scope.snapshot.as_ref();
        let tree = &self.agg_tree_of_scope(scope, tree, &request.derived, sec)?;
        let needs_scores = request.min_score.is_some() || agg_tree_needs_scores(tree);
        let (queries, all) = self.queries_of_scope(scope, &request.query, needs_scores, sec)?;
        let breakers = self.breaker_registry();
        if segments.is_empty() {
            return Ok(PartialAggsRun {
                aggs: quorix_agg::PartialAggs::default(),
                total: 0,
                declared: Some(declared_fields(shards, sec)),
            });
        }
        let unit_grouping = scope
            .has_unit_groups()
            .then(|| scope.unit_owners_and_names());
        let (agg_owners, agg_names): (&[usize], &[String]) = match &unit_grouping {
            Some((unit_owners, unit_names)) => (unit_owners.as_slice(), unit_names.as_slice()),
            None => (owners.as_slice(), resolved.indices.as_slice()),
        };
        let (aggs, total) = if all && !resolved.has_any_filter() && request.min_score.is_none() {
            let aggs = quorix_agg::execute_partial(
                tree,
                segments,
                sec,
                Some(&breakers),
                agg_owners,
                agg_names,
                None,
                |_, _| 1.0,
            )?;
            let live = |segment: &Arc<dyn SegmentReader>| {
                u64::from(quorix_common::BitsetView::count_ones(
                    &segment.effective_live_docs(sec),
                ))
            };
            (aggs, segments.iter().map(live).sum())
        } else {
            let analyzers = self.analyzers_for_targets(&resolved.indices);
            let (docs, scores) = self.eval_scope_filter_docs(
                scope,
                segments,
                del_gens,
                owners,
                &queries,
                &analyzers,
                sec,
                needs_scores,
                request.min_score,
            )?;
            let total = docs
                .iter()
                .zip(segments)
                .map(|(matches, segment)| matches.count_live(&segment.effective_live_docs(sec)))
                .sum();
            let matches = quorix_agg::MatchSource::new(docs);
            let aggs = quorix_agg::execute_partial(
                tree,
                segments,
                sec,
                Some(&breakers),
                agg_owners,
                agg_names,
                Some(&matches),
                |segment, doc| {
                    scores
                        .get(segment)
                        .and_then(|found| found.get(&doc).copied())
                        .unwrap_or(0.0)
                },
            )?;
            (aggs, total)
        };
        Ok(PartialAggsRun {
            aggs,
            total,
            declared: None,
        })
    }

    /// `tree` as the indices of `scope` read it, after a check against their mappings.
    pub(super) fn agg_tree_of_scope(
        &self,
        scope: &SearchScope,
        tree: &quorix_agg::AggTree,
        derived: &BTreeMap<String, quorix_index::DerivedFieldSpec>,
        sec: &SecurityContext,
    ) -> QuorixResult<quorix_agg::AggTree> {
        let shards = &scope.snapshot.shards;
        let tree = match shards.first() {
            Some(shard) => {
                let mut own = rewrite_agg_tree_scaled(tree, &shard.mapping_snapshot.load())?;
                self.rewrite_index_field_in_aggs(scope, &mut own, sec)?;
                own
            }
            None => tree.clone(),
        };
        for shard in shards {
            check_aggs_against_mapping(&tree, &shard.mapping_snapshot.load(), derived, sec)?;
        }
        Ok(tree)
    }

    /// `query` as every index of `scope` runs it, with the filters of its aliases, and whether
    /// all of them match every document.
    pub(super) fn queries_of_scope(
        &self,
        scope: &SearchScope,
        query: &Query,
        needs_scores: bool,
        sec: &SecurityContext,
    ) -> QuorixResult<(Vec<Query>, bool)> {
        let resolved = &scope.resolved;
        let mut queries = Vec::with_capacity(resolved.indices.len());
        let mut all = true;
        for (position, index) in resolved.indices.iter().enumerate() {
            let filters = resolved.filters_for(index);
            let mut own = if filters.is_empty() {
                query.clone()
            } else {
                wrap_query_with_alias_filters(query, filters)?
            };
            if let Some(shard) = scope.snapshot.shards.get(position) {
                let mapping = shard.mapping_snapshot.load();
                own = self.resolve_terms_lookups(&own, sec)?;
                own = rewrite_query_for_index(&own, &mapping)?;
                self.rewrite_index_field(scope, position, &mut own, sec)?;
                if scope.segment_range(position).is_empty() {
                    check_values_against_mapping(&own, &mapping, sec)?;
                }
                own = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                    &own,
                    Some(&mapping),
                    Some(&self.analyzers_for_index(&shard.name)),
                    false,
                )?;
            } else {
                own = self.rewrite_neural_for_search(&own, false)?;
            }
            all &= matches!(&own, Query::MatchAll(m)
                if !needs_scores || m.boost.to_bits() == 1.0_f32.to_bits());
            queries.push(own);
        }
        Ok((queries, all))
    }
}
