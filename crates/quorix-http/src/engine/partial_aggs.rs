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
    /// The partial results of `tree` over the documents that match the main query of `prepared`
    /// (never `post_filter`), by the rules of [`Self::search_scope_with_aggs`].
    pub(crate) fn partial_aggs(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        tree: &quorix_agg::AggTree,
        sec: &SecurityContext,
        prepared: &PreparedSearch,
    ) -> QuorixResult<PartialAggsRun> {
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
        let all = prepared.all_match_all(needs_scores);
        let breakers = self.breaker_registry();
        if segments.is_empty() {
            return Ok(PartialAggsRun {
                aggs: quorix_agg::PartialAggs::default(),
                total: 0,
                declared: Some(declared_fields(self, scope, shards, sec)),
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
            let aggs = quorix_agg::execute_partial_with_analyzers(
                tree,
                segments,
                sec,
                Some(&breakers),
                Some(&prepared.cancel),
                Some(&prepared.analyzers),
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
            let (docs, scores) = self.eval_prepared_filter_docs(
                scope,
                prepared,
                segments,
                del_gens,
                owners,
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
            let aggs = quorix_agg::execute_partial_with_analyzers(
                tree,
                segments,
                sec,
                Some(&breakers),
                Some(&prepared.cancel),
                Some(&prepared.analyzers),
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
        let mut tree = match shards.first() {
            Some(shard) => {
                let rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, 0);
                let raw = shard.unscoped_mapping.load();
                let visible = rules.visible_mapping(&raw);
                let mut own = rewrite_agg_tree_scaled(tree, visible.as_mapping())?;
                self.rewrite_index_field_in_aggs(scope, &mut own, sec)?;
                own
            }
            None => tree.clone(),
        };
        for (owner, shard) in shards.iter().enumerate() {
            let rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, owner);
            let raw = shard.unscoped_mapping.load();
            let visible = rules.visible_mapping(&raw);
            check_aggs_against_mapping(&tree, visible.as_mapping(), derived, &rules)?;
            mark_mapped_sort_fields(&mut tree, visible.as_mapping());
            if let Some(index) = scope.resolved.indices.get(owner) {
                mark_mapped_significant_fields(&mut tree, visible.as_mapping(), index);
            }
        }
        if !shards.is_empty() {
            check_top_hits_sort_mapped(&tree)?;
        }
        Ok(tree)
    }
}

fn check_top_hits_sort_mapped(tree: &quorix_agg::AggTree) -> QuorixResult<()> {
    for spec in tree.aggs.values() {
        if let quorix_agg::AggKind::Metric(quorix_agg::MetricAggSpec::TopHits(hits)) = &spec.kind {
            for sort in &hits.sort {
                if !sort.field.starts_with('_') && !sort.mapped {
                    return Err(QuorixError::QueryShard {
                        reason: format!(
                            "No mapping found for [{}] in order to sort on",
                            sort.field
                        ),
                        cause: None,
                    });
                }
            }
        }
        check_top_hits_sort_mapped(&spec.sub_aggs)?;
    }
    Ok(())
}
