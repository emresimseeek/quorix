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
            let aggs = self.execute_partial_for_scope(
                scope,
                tree,
                segments,
                sec,
                &breakers,
                Some(&prepared.cancel),
                &prepared.analyzers,
                owners,
                agg_owners,
                agg_names,
                None,
                &|_, _| 1.0,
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
            let aggs = self.execute_partial_for_scope(
                scope,
                tree,
                segments,
                sec,
                &breakers,
                Some(&prepared.cancel),
                &prepared.analyzers,
                owners,
                agg_owners,
                agg_names,
                Some(&matches),
                &|segment, doc| {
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

    /// Runs `execute_partial_with_analyzers` for `scope`, rewriting `filter`/`filters`
    /// sub-queries against each owner's own mapping when indices disagree on `scaled_float`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_partial_for_scope<S>(
        &self,
        scope: &SearchScope,
        tree: &quorix_agg::AggTree,
        segments: &[Arc<dyn SegmentReader>],
        sec: &SecurityContext,
        breakers: &CircuitBreakerRegistry,
        cancel: Option<&CancellationToken>,
        analyzers: &AnalyzerRegistry,
        shard_owners: &[usize],
        agg_owners: &[usize],
        agg_names: &[String],
        matches: Option<&quorix_agg::MatchSource>,
        score_of: &S,
    ) -> QuorixResult<quorix_agg::PartialAggs>
    where
        S: Fn(usize, u32) -> f32 + Sync,
    {
        if !self.needs_per_owner_scaled_rewrite(scope, tree, sec) {
            return quorix_agg::execute_partial_with_analyzers(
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
            );
        }
        let shards = &scope.snapshot.shards;
        let mut parts = Vec::new();
        for (owner, shard) in shards.iter().enumerate() {
            let idxs: Vec<usize> = shard_owners
                .iter()
                .enumerate()
                .filter_map(|(i, &o)| (o == owner).then_some(i))
                .collect();
            if idxs.is_empty() {
                continue;
            }
            let rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, owner);
            let raw = shard.unscoped_mapping.load();
            let visible = rules.visible_mapping(&raw);
            let owner_tree = rewrite_agg_tree_scaled(tree, visible.as_mapping())?;
            let owner_segs: Vec<Arc<dyn SegmentReader>> =
                idxs.iter().map(|&i| Arc::clone(&segments[i])).collect();
            let owner_agg_owners: Vec<usize> = idxs.iter().map(|&i| agg_owners[i]).collect();
            let owner_matches = matches.map(|m| {
                quorix_agg::MatchSource::new(
                    idxs.iter()
                        .map(|&i| {
                            m.segment(i)
                                .cloned()
                                .unwrap_or_else(quorix_agg::SegmentMatches::none)
                        })
                        .collect(),
                )
            });
            let part = quorix_agg::execute_partial_with_analyzers(
                &owner_tree,
                &owner_segs,
                sec,
                Some(breakers),
                cancel,
                Some(analyzers),
                &owner_agg_owners,
                agg_names,
                owner_matches.as_ref(),
                |local_seg, doc| score_of(idxs[local_seg], doc),
            )?;
            parts.push(part);
        }
        if parts.is_empty() {
            return Ok(quorix_agg::PartialAggs::default());
        }
        quorix_agg::reduce(parts, tree, Some(breakers))
    }

    fn needs_per_owner_scaled_rewrite(
        &self,
        scope: &SearchScope,
        tree: &quorix_agg::AggTree,
        sec: &SecurityContext,
    ) -> bool {
        scope.snapshot.shards.len() > 1
            && quorix_agg::supports_partial(tree).is_ok()
            && agg_tree_has_filter_query(tree)
            && scaled_float_mappings_differ(scope, sec)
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
        let defer_scaled = self.needs_per_owner_scaled_rewrite(scope, tree, sec);
        let mut tree = match shards.first() {
            Some(shard) => {
                let mut own = if defer_scaled {
                    tree.clone()
                } else {
                    let rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, 0);
                    let raw = shard.unscoped_mapping.load();
                    let visible = rules.visible_mapping(&raw);
                    rewrite_agg_tree_scaled(tree, visible.as_mapping())?
                };
                self.rewrite_index_field_in_aggs(scope, &mut own, sec)?;
                own
            }
            None => tree.clone(),
        };
        for (owner, shard) in shards.iter().enumerate() {
            let rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, owner);
            let raw = shard.unscoped_mapping.load();
            let visible = rules.visible_mapping(&raw);
            validate_ip_terms_missing(&tree, visible.as_mapping())?;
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

fn agg_tree_has_filter_query(tree: &quorix_agg::AggTree) -> bool {
    use quorix_agg::AggKind;
    tree.aggs.values().any(|spec| {
        matches!(
            spec.kind,
            AggKind::Filter(_) | AggKind::Filters(_) | AggKind::AdjacencyMatrix(_)
        ) || agg_tree_has_filter_query(&spec.sub_aggs)
    })
}

fn collect_scaled_float_paths(
    prefix: &str,
    fields: &BTreeMap<String, quorix_common::FieldMapping>,
    out: &mut std::collections::BTreeSet<String>,
) {
    for (name, field) in fields {
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        if field.field_type == FieldType::ScaledFloat {
            out.insert(path.clone());
        }
        if !field.sub_fields.is_empty() {
            collect_scaled_float_paths(&path, &field.sub_fields, out);
        }
    }
}

fn scaled_float_mappings_differ(scope: &SearchScope, sec: &SecurityContext) -> bool {
    let shards = &scope.snapshot.shards;
    let mut paths = std::collections::BTreeSet::new();
    for (owner, shard) in shards.iter().enumerate() {
        let rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, owner);
        let raw = shard.unscoped_mapping.load();
        let visible = rules.visible_mapping(&raw);
        collect_scaled_float_paths("", &visible.as_mapping().fields, &mut paths);
    }
    if paths.is_empty() {
        return false;
    }
    for name in &paths {
        let mut first: Option<Option<(FieldType, Option<u64>)>> = None;
        for (owner, shard) in shards.iter().enumerate() {
            let rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, owner);
            let raw = shard.unscoped_mapping.load();
            let visible = rules.visible_mapping(&raw);
            let cur = lookup_mapping_field(visible.as_mapping(), name)
                .map(|f| (f.field_type, f.scaling_factor.map(f64::to_bits)));
            match first {
                None => first = Some(cur),
                Some(prev) if prev != cur => return true,
                Some(_) => {}
            }
        }
    }
    false
}

fn validate_ip_terms_missing(
    tree: &quorix_agg::AggTree,
    mapping: &IndexMapping,
) -> QuorixResult<()> {
    use quorix_agg::AggKind;
    for spec in tree.aggs.values() {
        if let AggKind::Terms(t) = &spec.kind
            && let Some(quorix_agg::TermsMissing::String(m)) = &t.missing
            && lookup_mapping_field(mapping, &t.field)
                .is_some_and(|f| f.field_type == FieldType::Ip)
            && m.parse::<std::net::IpAddr>().is_err()
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!("'{m}' is not an IP string literal."),
            });
        }
        validate_ip_terms_missing(&spec.sub_aggs, mapping)?;
    }
    Ok(())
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
