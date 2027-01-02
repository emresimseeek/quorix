use super::*;

/// Result of a run over the shards that did not fail.
pub(crate) struct PartialRun<T> {
    /// What the run returned.
    pub(crate) value: T,
    /// The scope the run used: the targets that did not fail.
    pub(crate) scope: SearchScope,
    /// Positions of those targets in the scope the run started with.
    pub(crate) kept: Vec<usize>,
    /// The targets that failed.
    pub(crate) failures: Vec<ShardSearchFailure>,
}

/// One physical shard unit pinned inside a [`TargetSnapshot`].
#[derive(Clone)]
pub(crate) struct UnitSlice {
    /// Position of the owning index inside `SearchScope::resolved.indices`.
    pub(crate) target: usize,
    /// Shard engine of this unit.
    pub(crate) shard: Arc<IndexShard>,
    /// Range of this unit's segments inside `TargetSnapshot::segments`.
    pub(crate) segments: std::ops::Range<usize>,
}

/// Segments of all targets of one search. They are collected once, so that every step of the
/// search (hits, aggregations, highlighting, later scroll pages) reads the same documents.
#[derive(Clone)]
pub(crate) struct TargetSnapshot {
    pub(crate) segments: Vec<Arc<dyn SegmentReader>>,
    /// The same segments without the rules of a user.
    pub(crate) readers: Vec<Arc<QsegSegmentReader>>,
    /// Position of the owning target for every segment.
    pub(crate) owners: Vec<usize>,
    /// Representative shard per target, in target order.
    pub(crate) shards: Vec<Arc<IndexShard>>,
    /// Deletion generation of every segment.
    pub(crate) del_gens: Vec<u64>,
    /// Identity of every segment.
    pub(crate) ulids: Vec<SegmentUlid>,
    /// Rules of the user for every target; empty when nothing is hidden.
    pub(crate) rules: Vec<Arc<SecurityContext>>,
    /// Physical shard units when at least one target in the scope is split (empty for
    /// single-unit scopes so they keep today's path with zero extra allocation).
    pub(crate) units: Vec<UnitSlice>,
}

/// Resolved targets of a search together with their pinned segments.
#[derive(Clone)]
pub struct SearchScope {
    pub(crate) resolved: ResolvedTarget,
    pub(crate) snapshot: Arc<TargetSnapshot>,
    /// Derived fields of the request; their overlays are already in the snapshot.
    pub(crate) request_derived: Arc<BTreeMap<String, quorix_index::DerivedFieldSpec>>,
    /// `stats` groups the request named; its searches are counted under them as well.
    pub(crate) stats_groups: Vec<String>,
    /// Segments of the shards that failed only when they looked for documents. A search with
    /// `dfs_query_then_fetch` has collected their statistics before.
    pub(crate) counted: Vec<Arc<dyn SegmentReader>>,
    /// Base `_shard_doc` ordinal per index for cross-node/multi-index searches (empty when 0).
    pub(crate) shard_bases: BTreeMap<String, u32>,
    /// Full searched shard list per split index when a query contains `slice`.
    pub(crate) slice_shards: BTreeMap<String, Vec<u32>>,
}

impl SearchScope {
    /// Rules for the target at `owner`, or `fallback` when the scope has no per-index rules.
    pub(crate) fn rules_for<'a>(
        &'a self,
        owner: usize,
        fallback: &'a SecurityContext,
    ) -> &'a SecurityContext {
        self.snapshot.rules.get(owner).map_or(fallback, Arc::as_ref)
    }

    /// Rules for the index named `index`, or `fallback` when the scope has no per-index rules.
    pub(crate) fn rules_for_index<'a>(
        &'a self,
        index: &str,
        fallback: &'a SecurityContext,
    ) -> &'a SecurityContext {
        self.indices
            .iter()
            .position(|name| name == index)
            .and_then(|owner| self.snapshot.rules.get(owner))
            .map_or(fallback, Arc::as_ref)
    }
}

thread_local! {
    static SEARCH_CANCEL: std::cell::RefCell<Option<CancellationToken>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `f` with `cancel` installed as the ambient cancellation token for search execution on
/// this thread.
pub(crate) fn with_search_cancel<T>(cancel: CancellationToken, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<CancellationToken>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.0.take();
            SEARCH_CANCEL.with(|slot| *slot.borrow_mut() = previous);
        }
    }
    let _restore = Restore(SEARCH_CANCEL.with(|slot| slot.borrow_mut().replace(cancel)));
    f()
}

/// Combines the ambient search cancellation token (if any) with an optional request `timeout`.
pub(crate) fn current_search_cancel(timeout: Option<Duration>) -> CancellationToken {
    let base = SEARCH_CANCEL.with(|slot| slot.borrow().clone());
    match (base, timeout) {
        (Some(tok), Some(t)) => Instant::now()
            .checked_add(t)
            .map_or_else(|| tok.clone(), |d| tok.child_with_deadline(d)),
        (Some(tok), None) => tok,
        (None, Some(t)) => CancellationToken::with_timeout(t),
        (None, None) => CancellationToken::new(),
    }
}

/// Per-target and per-shard-unit prepared queries built once for a request, together with a
/// single cancellation/deadline token.
pub(crate) struct PreparedSearch {
    pub(crate) analyzers: Arc<AnalyzerRegistry>,
    /// Target-adapted `SearchRequest` templates (one per index target).
    pub(crate) targets: Vec<SearchRequest>,
    /// Target-adapted `post_filter` (one per index target).
    pub(crate) post_filters: Vec<Option<Query>>,
    /// Per-unit shard-rewritten `main_query` (populated only when any target contains `knn`).
    pub(crate) main_units: Vec<Option<Query>>,
    /// Per-unit shard-rewritten `post_filter` (populated only when any target contains `knn`).
    pub(crate) pf_units: Vec<Option<Query>>,
    /// Single deadline/cancellation token shared by k-NN rewrite, query, hybrid, and aggs.
    pub(crate) cancel: CancellationToken,
}

impl PreparedSearch {
    pub(crate) fn main_has_knn(&self) -> bool {
        !self.main_units.is_empty()
    }

    pub(crate) fn pf_has_knn(&self) -> bool {
        !self.pf_units.is_empty()
    }

    pub(crate) fn main_query(&self, group: usize, target: usize) -> &Query {
        self.main_units
            .get(group)
            .and_then(Option::as_ref)
            .unwrap_or(&self.targets[target].query)
    }

    pub(crate) fn post_filter_query(&self, group: usize, target: usize) -> Option<&Query> {
        self.pf_units
            .get(group)
            .and_then(Option::as_ref)
            .or_else(|| self.post_filters[target].as_ref())
    }

    /// Query used for collecting hits (`main_query AND post_filter` when `post_filter` is set).
    /// When `main` is already a `Bool` wrapper around `Hybrid` (e.g. an alias filter), appends
    /// `post_filter` to its `filter` list instead of double-wrapping `bool.must`.
    pub(crate) fn hit_query(&self, group: usize, target: usize) -> Query {
        let main = self.main_query(group, target);
        match self.post_filter_query(group, target) {
            None => main.clone(),
            Some(pf) => match main {
                Query::Bool(b)
                    if b.must.len() == 1
                        && b.should.is_empty()
                        && b.must_not.is_empty()
                        && matches!(b.must[0], Query::Hybrid(_)) =>
                {
                    let mut out = b.clone();
                    out.filter.push(pf.clone());
                    Query::Bool(out)
                }
                _ => Query::Bool(BoolQuery {
                    must: vec![main.clone()],
                    filter: vec![pf.clone()],
                    should: Vec::new(),
                    must_not: Vec::new(),
                    minimum_should_match: None,
                    boost: 1.0,
                }),
            },
        }
    }

    /// Whether every target's main query matches all documents (with unit boost when scoring).
    pub(crate) fn all_match_all(&self, needs_scores: bool) -> bool {
        !self.main_has_knn()
            && self.targets.iter().all(|req| {
                matches!(&req.query, Query::MatchAll(m)
                    if !needs_scores || m.boost.to_bits() == 1.0_f32.to_bits())
            })
    }
}

/// What a query step keeps for its fetch step: the request of every index and the state of the
/// coordinator. It is dropped with the search; the segments belong to the [`SearchScope`].
pub(crate) struct QueryContext {
    pub(super) groups: Vec<quorix_search::SearchGroup>,
    pub(super) analyzers: Arc<AnalyzerRegistry>,
    pub(super) state: quorix_search::QueryState,
    /// Per-unit shard-rewritten `main_query` (never includes `post_filter`), shared with
    /// distributed fetch `inner_hits`. Empty when `main_query` contains no `knn` clause.
    pub(super) resolved_main_queries: Vec<Option<Query>>,
    pub(super) force_shard_doc: bool,
}

impl std::ops::Deref for SearchScope {
    type Target = ResolvedTarget;

    fn deref(&self) -> &ResolvedTarget {
        &self.resolved
    }
}

impl SearchScope {
    /// Segments of the target at `position`.
    pub(crate) fn segment_range(&self, position: usize) -> std::ops::Range<usize> {
        let owners = &self.snapshot.owners;
        owners.partition_point(|&o| o < position)..owners.partition_point(|&o| o <= position)
    }

    /// Whether this scope uses separate physical shard-unit groups.
    pub(crate) fn has_unit_groups(&self) -> bool {
        !self.snapshot.units.is_empty()
    }

    /// Number of search groups (physical units when split, otherwise target indices).
    pub(crate) fn group_count(&self) -> usize {
        if self.snapshot.units.is_empty() {
            self.resolved.indices.len()
        } else {
            self.snapshot.units.len()
        }
    }

    /// Target index position owning `group`.
    pub(crate) fn group_target(&self, group: usize) -> usize {
        if self.snapshot.units.is_empty() {
            group
        } else {
            self.snapshot.units[group].target
        }
    }

    /// Shard engine owning `group`.
    pub(crate) fn group_shard(&self, group: usize) -> Option<&Arc<IndexShard>> {
        if self.snapshot.units.is_empty() {
            self.snapshot.shards.get(group)
        } else {
            self.snapshot.units.get(group).map(|u| &u.shard)
        }
    }

    /// Segment range inside `snapshot.segments` belonging to `group`.
    pub(crate) fn group_segment_range(&self, group: usize) -> std::ops::Range<usize> {
        if self.snapshot.units.is_empty() {
            self.segment_range(group)
        } else {
            self.snapshot.units[group].segments.clone()
        }
    }

    /// Visits every pinned shard unit in this scope (or every target shard when single-unit).
    pub(crate) fn for_each_shard(&self, mut f: impl FnMut(&Arc<IndexShard>)) {
        if self.snapshot.units.is_empty() {
            for shard in &self.snapshot.shards {
                f(shard);
            }
        } else {
            for unit in &self.snapshot.units {
                f(&unit.shard);
            }
        }
    }

    /// Per-segment unit owner ids and matching index names for partial aggregation execution.
    pub(crate) fn unit_owners_and_names(&self) -> (Vec<usize>, Vec<String>) {
        let mut unit_owners = Vec::with_capacity(self.snapshot.segments.len());
        let mut unit_names = Vec::with_capacity(self.snapshot.units.len());
        for (unit_idx, unit) in self.snapshot.units.iter().enumerate() {
            unit_names.push(self.resolved.indices[unit.target].clone());
            unit_owners.resize(unit_owners.len() + unit.segments.len(), unit_idx);
        }
        (unit_owners, unit_names)
    }

    /// The scope of the targets at `positions` (ascending), with their segments only.
    pub(crate) fn restrict(&self, positions: &[usize]) -> SearchScope {
        let raw = self.snapshot.as_ref();
        let mut snapshot = TargetSnapshot {
            segments: Vec::new(),
            readers: Vec::new(),
            owners: Vec::new(),
            shards: Vec::with_capacity(positions.len()),
            del_gens: Vec::new(),
            ulids: Vec::new(),
            rules: Vec::new(),
            units: Vec::new(),
        };
        for (owner, &position) in positions.iter().enumerate() {
            if raw.units.is_empty() {
                for segment in self.segment_range(position) {
                    snapshot.segments.push(Arc::clone(&raw.segments[segment]));
                    snapshot.readers.push(Arc::clone(&raw.readers[segment]));
                    snapshot.owners.push(owner);
                    snapshot.del_gens.push(raw.del_gens[segment]);
                    snapshot.ulids.push(raw.ulids[segment]);
                }
            } else {
                for unit in raw.units.iter().filter(|u| u.target == position) {
                    let start = snapshot.segments.len();
                    for segment in unit.segments.clone() {
                        snapshot.segments.push(Arc::clone(&raw.segments[segment]));
                        snapshot.readers.push(Arc::clone(&raw.readers[segment]));
                        snapshot.owners.push(owner);
                        snapshot.del_gens.push(raw.del_gens[segment]);
                        snapshot.ulids.push(raw.ulids[segment]);
                    }
                    let end = snapshot.segments.len();
                    snapshot.units.push(UnitSlice {
                        target: owner,
                        shard: Arc::clone(&unit.shard),
                        segments: start..end,
                    });
                }
            }
            snapshot.shards.push(Arc::clone(&raw.shards[position]));
            if let Some(rules) = raw.rules.get(position) {
                snapshot.rules.push(Arc::clone(rules));
            }
        }
        let indices: Vec<String> = positions
            .iter()
            .map(|&position| self.resolved.indices[position].clone())
            .collect();
        let index_filters = self
            .resolved
            .index_filters
            .iter()
            .filter(|(name, _)| indices.contains(name))
            .map(|(name, filters)| (name.clone(), filters.clone()))
            .collect();
        let index_shards = self
            .resolved
            .index_shards
            .iter()
            .filter(|(name, _)| indices.contains(name))
            .map(|(name, shards)| (name.clone(), shards.clone()))
            .collect();
        SearchScope {
            resolved: ResolvedTarget {
                indices,
                index_filters,
                index_shards,
                unassigned_shards: self.resolved.unassigned_shards,
            },
            snapshot: Arc::new(snapshot),
            request_derived: Arc::clone(&self.request_derived),
            stats_groups: self.stats_groups.clone(),
            counted: self.counted.clone(),
            shard_bases: self.shard_bases.clone(),
            slice_shards: self.slice_shards.clone(),
        }
    }

    /// The scope keeping only the shard units at `kept_units` (ascending).
    pub(crate) fn restrict_units(&self, kept_units: &[usize]) -> SearchScope {
        let raw = self.snapshot.as_ref();
        if raw.units.is_empty() {
            return self.clone();
        }
        let mut snapshot = TargetSnapshot {
            segments: Vec::new(),
            readers: Vec::new(),
            owners: Vec::new(),
            shards: Vec::new(),
            del_gens: Vec::new(),
            ulids: Vec::new(),
            rules: Vec::new(),
            units: Vec::with_capacity(kept_units.len()),
        };
        let mut indices = Vec::new();
        let mut target_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut index_shards: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
        for &unit_idx in kept_units {
            let unit = &raw.units[unit_idx];
            let owner = match target_map.get(&unit.target) {
                Some(&existing) => existing,
                None => {
                    let pos = indices.len();
                    target_map.insert(unit.target, pos);
                    indices.push(self.resolved.indices[unit.target].clone());
                    snapshot.shards.push(Arc::clone(&raw.shards[unit.target]));
                    if let Some(rules) = raw.rules.get(unit.target) {
                        snapshot.rules.push(Arc::clone(rules));
                    }
                    pos
                }
            };
            let start = snapshot.segments.len();
            for segment in unit.segments.clone() {
                snapshot.segments.push(Arc::clone(&raw.segments[segment]));
                snapshot.readers.push(Arc::clone(&raw.readers[segment]));
                snapshot.owners.push(owner);
                snapshot.del_gens.push(raw.del_gens[segment]);
                snapshot.ulids.push(raw.ulids[segment]);
            }
            let end = snapshot.segments.len();
            index_shards
                .entry(indices[owner].clone())
                .or_default()
                .insert(unit.shard.key.shard);
            snapshot.units.push(UnitSlice {
                target: owner,
                shard: Arc::clone(&unit.shard),
                segments: start..end,
            });
        }
        let index_filters = self
            .resolved
            .index_filters
            .iter()
            .filter(|(name, _)| indices.contains(name))
            .map(|(name, filters)| (name.clone(), filters.clone()))
            .collect();
        SearchScope {
            resolved: ResolvedTarget {
                indices,
                index_filters,
                index_shards,
                unassigned_shards: self.resolved.unassigned_shards,
            },
            snapshot: Arc::new(snapshot),
            request_derived: Arc::clone(&self.request_derived),
            stats_groups: self.stats_groups.clone(),
            counted: self.counted.clone(),
            shard_bases: self.shard_bases.clone(),
            slice_shards: self.slice_shards.clone(),
        }
    }

    /// Counts a lookup of the request cache for the shards of the scope.
    pub(crate) fn note_request_cache(&self, hit: bool) {
        for shard in &self.snapshot.shards {
            let counter = if hit {
                &shard.stats.request_cache_hits
            } else {
                &shard.stats.request_cache_misses
            };
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Name of the index that owns the segment.
    pub(super) fn index_of_segment(&self, segment: usize) -> &str {
        self.snapshot
            .owners
            .get(segment)
            .and_then(|&owner| self.resolved.indices.get(owner))
            .map_or("", String::as_str)
    }
}

impl SingleNodeEngine {
    /// Number of shards that a search over `targets` looks at: all shards of an index, or the
    /// ones its routing selects.
    pub(crate) fn shard_total_of(&self, targets: &ResolvedTarget) -> u32 {
        let state = self.store.current_state();
        let total: u64 = targets
            .indices
            .iter()
            .map(|name| match targets.index_shards.get(name) {
                Some(selected) => selected.len() as u64,
                None => state
                    .index_by_name(name)
                    .map_or(1, |meta| u64::from(meta.settings.number_of_shards.max(1))),
            })
            .sum();
        u32::try_from(total).unwrap_or(u32::MAX)
    }

    /// Resolves a comma-separated / wildcard / exclusion / `_all` / `_none` / alias expression
    /// into concrete index names (without rejecting closed indices — used by metadata/admin ops).
    pub fn resolve_indices(
        &self,
        expr: Option<&str>,
        ignore_unavailable: bool,
        allow_no_indices: bool,
    ) -> QuorixResult<Vec<String>> {
        let state = self.store.current_state();
        let resolved = resolve_targets(
            &state,
            expr,
            TargetOptions {
                ignore_unavailable,
                allow_no_indices,
            },
        )?;
        Ok(resolved.indices)
    }

    /// Resolves a target expression into concrete index names plus any per-index alias filters,
    /// enforcing closed-index (`400 index_closed_exception`) and `index.blocks.read` checks.
    pub fn resolve_search_targets(
        &self,
        expr: Option<&str>,
        ignore_unavailable: bool,
        allow_no_indices: bool,
    ) -> QuorixResult<ResolvedTarget> {
        self.resolve_search_targets_expanding(expr, ignore_unavailable, allow_no_indices, false)
    }

    /// Like [`Self::resolve_search_targets`]; a wildcard skips closed indices unless
    /// `expand_closed` (`expand_wildcards` has `closed` or `all`).
    pub fn resolve_search_targets_expanding(
        &self,
        expr: Option<&str>,
        ignore_unavailable: bool,
        allow_no_indices: bool,
        expand_closed: bool,
    ) -> QuorixResult<ResolvedTarget> {
        let state = self.store.current_state();
        let components: Vec<&str> = expr
            .map(|e| {
                e.split(',')
                    .map(str::trim)
                    .filter(|c| !c.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let wildcard_only = !expand_closed
            && (components.is_empty()
                || components.iter().any(|c| c.contains('*') || *c == "_all"));
        let named = |name: &str| {
            components.iter().any(|c| {
                !c.contains('*') && *c != "_all" && (*c == name || state.index_by_name(c).is_none())
            })
        };
        let mut resolved = resolve_targets(
            &state,
            expr,
            TargetOptions {
                ignore_unavailable,
                allow_no_indices,
            },
        )?;
        let had_indices = !resolved.indices.is_empty();
        let mut kept = Vec::with_capacity(resolved.indices.len());
        let mut unassigned: Option<QuorixError> = None;
        for name in resolved.indices {
            if let Some(meta) = state.index_by_name(&name) {
                match crate::indices_ops::check_read_allowed(meta).and_then(|()| {
                    // In a cluster, the coordinator reports unassigned shards as failed shards
                    // (and honors `allow_partial_search_results=false`) instead of dropping them
                    // here into `unassigned_shards`.
                    if self.cluster().is_clustered() {
                        Ok(())
                    } else {
                        self.check_primaries_for_read(meta)
                    }
                }) {
                    Ok(()) => {
                        // A closed shard of a split index is one the search does not reach.
                        let closed = self.failed_shards_of(meta.uuid).len();
                        resolved.unassigned_shards = resolved
                            .unassigned_shards
                            .saturating_add(u32::try_from(closed).unwrap_or(u32::MAX));
                        kept.push(name);
                    }
                    Err(err)
                        if wildcard_only
                            && crate::indices_ops::is_closed_error(&err)
                            && !named(&name) =>
                    {
                        resolved.index_filters.remove(&name);
                    }
                    Err(err) if ignore_unavailable && crate::indices_ops::is_closed_error(&err) => {
                        resolved.index_filters.remove(&name);
                    }
                    Err(err @ QuorixError::SearchPhase { .. }) => {
                        resolved.index_filters.remove(&name);
                        resolved.unassigned_shards = resolved
                            .unassigned_shards
                            .saturating_add(meta.settings.number_of_shards.max(1));
                        unassigned.get_or_insert(err);
                    }
                    Err(err) => return Err(err),
                }
            } else {
                kept.push(name);
            }
        }
        if kept.is_empty()
            && let Some(err) = unassigned
        {
            return Err(err);
        }
        if kept.is_empty()
            && had_indices
            && !allow_no_indices
            && let Some(first) = expr
        {
            return Err(QuorixError::IndexNotFound {
                index: first.to_owned(),
                index_uuid: Some("_na_".to_owned()),
            });
        }
        resolved.indices = kept;
        Ok(resolved)
    }

    /// Limits `resolved` to the shards that the `routing` and `preference` of a request, and the
    /// search routing of the aliases it names, select.
    pub fn restrict_search_routing(
        &self,
        resolved: &mut ResolvedTarget,
        expr: Option<&str>,
        params: &BTreeMap<String, String>,
    ) -> QuorixResult<()> {
        crate::routing_ops::restrict_with(
            &self.store.current_state(),
            expr,
            params.get("routing").map(String::as_str),
            params.get("preference").map(String::as_str),
            resolved,
            |meta| self.unit_count_for(meta) > 1,
        )
        .map(drop)
    }

    /// Pins the current segments of `resolved` for one search.
    pub fn open_search_scope(&self, resolved: ResolvedTarget) -> QuorixResult<SearchScope> {
        self.pin_targets(resolved, |_, shard| self.prepare_shard_for_search(shard))
    }

    /// Pins the segments of `resolved` after `prepare` ran for every selected shard unit.
    /// Single-unit indices leave `TargetSnapshot::units` empty so they keep today's path.
    pub(super) fn pin_targets(
        &self,
        resolved: ResolvedTarget,
        prepare: impl Fn(&str, &Arc<IndexShard>) -> QuorixResult<()>,
    ) -> QuorixResult<SearchScope> {
        let mut snapshot = TargetSnapshot {
            segments: Vec::new(),
            readers: Vec::new(),
            owners: Vec::new(),
            shards: Vec::with_capacity(resolved.indices.len()),
            del_gens: Vec::new(),
            ulids: Vec::new(),
            rules: Vec::new(),
            units: Vec::new(),
        };
        let mut target_units: Vec<(Vec<Arc<IndexShard>>, bool)> =
            Vec::with_capacity(resolved.indices.len());
        let mut any_split = false;
        for name in &resolved.indices {
            let mut local = self.shard_units(name)?;
            let meta = local[0].metadata_snapshot.load_full();
            let split = self.unit_count_for(&meta) > 1
                || local.len() > 1
                || local.iter().any(|s| s.key.shard != 0);
            if split {
                local.sort_by_key(|s| s.key.shard);
            }
            any_split |= split;
            target_units.push((local, split));
        }
        // Prepare every selected unit before taking snapshots so PIT/scroll observe all units
        // as closely together as possible.
        let mut selected_units: Vec<(usize, Arc<IndexShard>)> = Vec::new();
        for (idx, (name, (local, split))) in resolved.indices.iter().zip(target_units).enumerate() {
            let repr = Arc::clone(&local[0]);
            let selected = resolved.index_shards.get(name);
            let mut found_units = BTreeSet::new();
            for shard in local {
                let wanted = if split {
                    selected.is_none_or(|set| set.contains(&shard.key.shard))
                } else {
                    true
                };
                if !wanted {
                    continue;
                }
                if split {
                    found_units.insert(shard.key.shard);
                }
                prepare(name, &shard)?;
                selected_units.push((idx, shard));
            }
            if split && let Some(expected) = selected {
                let missing: Vec<String> = expected
                    .iter()
                    .filter(|unit| !found_units.contains(unit))
                    .map(|unit| format!("{name}[{unit}]"))
                    .collect();
                if !missing.is_empty() {
                    return Err(QuorixError::NoLocalCopy {
                        index: missing.join(","),
                    });
                }
            }
            snapshot.shards.push(repr);
        }
        if any_split {
            snapshot.units.reserve(selected_units.len());
        }
        for (idx, shard) in selected_units {
            let start = snapshot.segments.len();
            for reader in shard.readers.snapshot().iter() {
                snapshot.del_gens.push(reader.del_gen());
                snapshot.ulids.push(reader.segment_ulid());
                snapshot
                    .segments
                    .push(Arc::clone(reader) as Arc<dyn SegmentReader>);
                snapshot.readers.push(Arc::clone(reader));
                snapshot.owners.push(idx);
            }
            let end = snapshot.segments.len();
            if any_split {
                snapshot.units.push(UnitSlice {
                    target: idx,
                    shard,
                    segments: start..end,
                });
            }
        }
        Ok(SearchScope {
            resolved,
            snapshot: Arc::new(snapshot),
            request_derived: Arc::default(),
            stats_groups: Vec::new(),
            counted: Vec::new(),
            shard_bases: BTreeMap::new(),
            slice_shards: BTreeMap::new(),
        })
    }

    pub(crate) fn open_targets(&self, targets: &[String]) -> QuorixResult<SearchScope> {
        self.open_search_scope(ResolvedTarget {
            indices: targets.to_vec(),
            ..ResolvedTarget::default()
        })
    }

    /// Evaluates filter docs per segment, grouping join queries (`has_child`/`has_parent`) by
    /// shard unit on split indices so relatives never match across different units.
    #[allow(clippy::type_complexity)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_scope_filter_docs(
        &self,
        scope: &SearchScope,
        segments: &[Arc<dyn SegmentReader>],
        seg_del_gens: &[u64],
        owners: &[usize],
        per_target_queries: &[Query],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        needs_scores: bool,
        cancel: &CancellationToken,
        min_score: Option<f32>,
    ) -> QuorixResult<(
        Vec<quorix_agg::SegmentMatches>,
        Vec<hashbrown::HashMap<u32, f32>>,
    )> {
        let has_special = per_target_queries
            .iter()
            .any(quorix_query::join_scope::contains_join_or_knn_any);
        if scope.has_unit_groups() && (needs_scores || has_special) {
            let mut unit_owners = Vec::with_capacity(segments.len());
            let mut unit_queries = Vec::with_capacity(scope.snapshot.units.len());
            for (unit_idx, unit) in scope.snapshot.units.iter().enumerate() {
                unit_queries.push(per_target_queries[unit.target].clone());
                unit_owners.resize(unit_owners.len() + unit.segments.len(), unit_idx);
            }
            return self.evaluate_filter_docs_inner(
                segments,
                seg_del_gens,
                &unit_owners,
                &unit_queries,
                analyzers,
                sec,
                needs_scores,
                has_special,
                cancel,
                min_score,
            );
        }
        self.evaluate_filter_docs_inner(
            segments,
            seg_del_gens,
            owners,
            per_target_queries,
            analyzers,
            sec,
            needs_scores,
            has_special,
            cancel,
            min_score,
        )
    }

    #[allow(clippy::type_complexity)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_filter_docs_per_segment(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        seg_del_gens: &[u64],
        owners: &[usize],
        per_target_queries: &[Query],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        needs_scores: bool,
        cancel: &CancellationToken,
        min_score: Option<f32>,
    ) -> QuorixResult<(
        Vec<quorix_agg::SegmentMatches>,
        Vec<hashbrown::HashMap<u32, f32>>,
    )> {
        let has_special = per_target_queries
            .iter()
            .any(quorix_query::join_scope::contains_join_or_knn_any);
        self.evaluate_filter_docs_inner(
            segments,
            seg_del_gens,
            owners,
            per_target_queries,
            analyzers,
            sec,
            needs_scores,
            has_special,
            cancel,
            min_score,
        )
    }

    #[allow(clippy::type_complexity)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_filter_docs_inner(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        seg_del_gens: &[u64],
        owners: &[usize],
        per_target_queries: &[Query],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        needs_scores: bool,
        has_special: bool,
        cancel: &CancellationToken,
        min_score: Option<f32>,
    ) -> QuorixResult<(
        Vec<quorix_agg::SegmentMatches>,
        Vec<hashbrown::HashMap<u32, f32>>,
    )> {
        if needs_scores {
            return scored_matches_per_segment(
                segments,
                owners,
                per_target_queries,
                &[],
                analyzers,
                sec,
                &self.breaker_registry(),
                cancel,
                min_score,
            );
        }
        // The relatives of a document sit in any segment of its index, and a new segment changes
        // what an older one matches: such matches are found first and never cached. Likewise,
        // shard-level k-NN winners depend on every segment in the unit and are never cached per
        // segment.
        let mut non_cacheable = vec![false; per_target_queries.len()];
        let mut resolved_queries = std::borrow::Cow::Borrowed(per_target_queries);
        if has_special {
            let breakers = self.breaker_registry();
            for (target, query) in per_target_queries.iter().enumerate() {
                let has_join = quorix_query::join_scope::contains_join(query);
                let has_knn_any = quorix_query::contains_knn_or_resolved(query);
                if !has_join && !has_knn_any {
                    continue;
                }
                non_cacheable[target] = true;
                if !has_join && !quorix_query::contains_knn(query) {
                    continue;
                }
                let shard: Vec<&dyn SegmentReader> = segments
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| owners.get(i).copied().unwrap_or(0) == target)
                    .map(|(_, segment)| segment.as_ref())
                    .collect();
                let mut next = query.clone();
                if has_join {
                    next = quorix_query::join_scope::resolve_joins(
                        next,
                        &shard,
                        sec,
                        analyzers,
                        quorix_query::QueryExecOptions::default().bm25,
                    )?;
                }
                if let Some(rewritten) = quorix_query::rewrite_knn_if_needed(
                    &next,
                    &quorix_query::KnnRewriteContext {
                        segments: &shard,
                        sec,
                        analyzers,
                        cancel,
                        breakers: Some(&breakers),
                        keep_explain_meta: false,
                        index_ef_search: None,
                    },
                )? {
                    next = rewritten;
                }
                resolved_queries.to_mut()[target] = next;
            }
        }
        let per_target_queries: &[Query] = &resolved_queries;
        let can_cache = crate::field_rules::can_cache_filter(sec);
        let query_keys: Vec<Option<String>> = per_target_queries
            .iter()
            .zip(&non_cacheable)
            .map(|(q, &skip)| (can_cache && !skip).then(|| format!("{q:?}")))
            .collect();

        let mut per_seg_docs: Vec<Option<quorix_agg::SegmentMatches>> = vec![None; segments.len()];
        let mut uncached: Vec<usize> = Vec::new();
        if can_cache {
            let cache = self.filter_cache.read().unwrap_or_else(|p| p.into_inner());
            for (seg_idx, seg) in segments.iter().enumerate() {
                let owner = owners.get(seg_idx).copied().unwrap_or(0);
                if let Some(Some(q_key)) = query_keys.get(owner) {
                    let key = (
                        seg.cache_id(),
                        seg.segment_ulid(),
                        seg_del_gens[seg_idx],
                        q_key.clone(),
                    );
                    if let Some(hit) = cache.get(&key) {
                        per_seg_docs[seg_idx] = Some(hit);
                        continue;
                    }
                }
                uncached.push(seg_idx);
            }
        } else {
            uncached.extend(0..segments.len());
        }

        let bitset_bytes: u64 = uncached
            .iter()
            .map(|&seg_idx| {
                u64::from(segments[seg_idx].effective_live_docs(sec).max_doc()).div_ceil(8)
            })
            .sum();
        let _bitset_res = self
            .breaker_registry()
            .reserve(quorix_common::BreakerKind::Request, bitset_bytes)?;
        let opts = quorix_query::QueryExecOptions::default();
        let eval_segment = |seg_idx: usize| -> QuorixResult<SegmentFilterEval> {
            let seg = &segments[seg_idx];
            let owner = owners.get(seg_idx).copied().unwrap_or(0);
            let q = &per_target_queries[owner];
            // Only the match set is needed: no per-hit state, no scores, and no bitset when
            // the whole segment matches or is disjoint.
            let (matched, exec_stats) =
                quorix_query::execute_query_filter_match(q, seg.as_ref(), sec, analyzers, opts)?;
            Ok((matched, usize::try_from(exec_stats.docs_matched).ok()))
        };
        let computed: Vec<(usize, QuorixResult<SegmentFilterEval>)> = if uncached.len() > 1 {
            let results =
                quorix_query::parallel_map_indices(uncached.len(), |i| eval_segment(uncached[i]));
            uncached.iter().copied().zip(results).collect()
        } else {
            uncached
                .iter()
                .map(|&seg_idx| (seg_idx, eval_segment(seg_idx)))
                .collect()
        };

        let mut new_cache_entries: Vec<(FilterCacheKey, CachedFilter)> = Vec::new();
        for (seg_idx, res) in computed {
            let (matched, match_count) = res?;
            let (cached, seg_matches) = match matched {
                quorix_query::SegmentFilterMatch::Empty => {
                    (CachedFilter::Empty, quorix_agg::SegmentMatches::none())
                }
                quorix_query::SegmentFilterMatch::All => {
                    (CachedFilter::All, quorix_agg::SegmentMatches::all())
                }
                quorix_query::SegmentFilterMatch::Bitset(docs) => {
                    let cached = match match_count {
                        Some(count) => CachedFilter::from_bitset_counted(&docs, count),
                        None => CachedFilter::from_bitset(&docs),
                    };
                    let seg_matches = cached.to_matches();
                    (cached, seg_matches)
                }
            };
            if can_cache {
                let owner = owners.get(seg_idx).copied().unwrap_or(0);
                if let Some(Some(q_key)) = query_keys.get(owner) {
                    new_cache_entries.push((
                        (
                            segments[seg_idx].cache_id(),
                            segments[seg_idx].segment_ulid(),
                            seg_del_gens[seg_idx],
                            q_key.clone(),
                        ),
                        cached,
                    ));
                }
            }
            per_seg_docs[seg_idx] = Some(seg_matches);
        }
        if !new_cache_entries.is_empty() {
            let token = Arc::as_ptr(&self.filter_cache) as usize;
            let mut cache = self.filter_cache.write().unwrap_or_else(|p| p.into_inner());
            for (k, v) in new_cache_entries {
                let cache_id = k.0;
                cache.insert(k, v);
                if cache_id != 0
                    && let Some(seg) = segments.iter().find(|s| s.cache_id() == cache_id)
                {
                    let weak = Arc::downgrade(&self.filter_cache);
                    seg.register_drop_hook(
                        token,
                        Box::new(move || {
                            if let Some(c) = weak.upgrade()
                                && let Ok(mut g) = c.write()
                            {
                                g.evict_segment(cache_id);
                            }
                        }),
                    );
                }
            }
        }

        let docs_out = per_seg_docs
            .into_iter()
            .map(|opt| opt.unwrap_or_else(quorix_agg::SegmentMatches::none))
            .collect();
        Ok((docs_out, Vec::new()))
    }

    /// The failure of a specific shard unit of `index` with `cause`.
    pub(crate) fn unit_failure(
        &self,
        index: &str,
        shard: u32,
        cause: QuorixError,
    ) -> ShardSearchFailure {
        ShardSearchFailure {
            index: index.to_owned(),
            index_uuid: self.shard(index).ok().map(|shard| shard.uuid.to_string()),
            shard,
            node: Some(self.local_node().id.as_str().to_owned()),
            cause: Box::new(cause),
        }
    }

    /// The failure of the shard of `index` with `cause`.
    pub(crate) fn shard_failure(&self, index: &str, cause: QuorixError) -> ShardSearchFailure {
        self.unit_failure(index, 0, cause)
    }

    /// Evaluates the main query of `prepared` (never `post_filter`) per segment for aggregations
    /// or `terminate_after`. Uses per-unit queries when any target contained a `knn` clause.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn eval_prepared_filter_docs(
        &self,
        scope: &SearchScope,
        prepared: &PreparedSearch,
        segments: &[Arc<dyn SegmentReader>],
        del_gens: &[u64],
        owners: &[usize],
        sec: &SecurityContext,
        needs_scores: bool,
        min_score: Option<f32>,
    ) -> QuorixResult<(
        Vec<quorix_agg::SegmentMatches>,
        Vec<hashbrown::HashMap<u32, f32>>,
    )> {
        if prepared.main_has_knn() {
            let mut unit_owners = Vec::with_capacity(segments.len());
            let mut unit_queries = Vec::with_capacity(scope.group_count());
            for group in 0..scope.group_count() {
                let target = scope.group_target(group);
                unit_queries.push(prepared.main_query(group, target).clone());
                unit_owners.resize(
                    unit_owners.len() + scope.group_segment_range(group).len(),
                    group,
                );
            }
            return self.evaluate_filter_docs_per_segment(
                segments,
                del_gens,
                &unit_owners,
                &unit_queries,
                &prepared.analyzers,
                sec,
                needs_scores,
                &prepared.cancel,
                min_score,
            );
        }
        let per_target: std::borrow::Cow<'_, [Query]> = if prepared.targets.len() == 1 {
            std::borrow::Cow::Borrowed(std::slice::from_ref(&prepared.targets[0].query))
        } else {
            std::borrow::Cow::Owned(prepared.targets.iter().map(|r| r.query.clone()).collect())
        };
        self.eval_scope_filter_docs(
            scope,
            segments,
            del_gens,
            owners,
            &per_target,
            &prepared.analyzers,
            sec,
            needs_scores,
            &prepared.cancel,
            min_score,
        )
    }

    /// Returns the first `limit` matching document `_id`s in segment `doc_id` order
    /// (used for `terminate_after` when sorting is requested).
    pub(super) fn first_n_matching_ids(
        &self,
        scope: &SearchScope,
        prepared: &PreparedSearch,
        limit: usize,
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<String>> {
        let TargetSnapshot {
            segments,
            owners,
            del_gens,
            ..
        } = scope.snapshot.as_ref();
        let (per_seg_docs, _) = self.eval_prepared_filter_docs(
            scope, prepared, segments, del_gens, owners, sec, false, None,
        )?;
        let mut out = Vec::with_capacity(limit);
        for (seg_idx, docs) in per_seg_docs.into_iter().enumerate() {
            if out.len() >= limit {
                break;
            }
            let Some(seg) = segments.get(seg_idx) else {
                continue;
            };
            let id_idx = seg.id_primary_index(sec);
            let mut by_doc: HashMap<u32, String> = HashMap::new();
            for (id, entry) in id_idx.iter().flatten() {
                by_doc.insert(entry.doc_id, id.to_owned());
            }
            let max_doc = seg.effective_live_docs(sec).max_doc();
            for &doc_id in docs.doc_ids(max_doc).iter() {
                if out.len() >= limit {
                    break;
                }
                if let Some(id_str) = by_doc.remove(&doc_id) {
                    out.push(id_str);
                }
            }
        }
        Ok(out)
    }

    /// Limits `result` to the first `limit` matching documents per shard unit, reusing the
    /// request's `prepared` queries, `post_filter`, and `cancel` token.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_terminate_after(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        prepared: &PreparedSearch,
        limit: u64,
        result: &mut EngineSearchResult,
        sec: &SecurityContext,
        force_shard_doc: bool,
    ) -> QuorixResult<()> {
        let cap = usize::try_from(limit).unwrap_or(usize::MAX);
        if scope.has_unit_groups() || scope.indices.len() > 1 {
            let Some(capped_scope) =
                self.cap_scope_to_first_n_per_unit(scope, prepared, cap, sec)?
            else {
                result.terminated_early = Some(false);
                return Ok(());
            };
            let mut limited = self.search_scope_with_prepared(
                &capped_scope,
                request,
                prepared,
                sec,
                force_shard_doc,
            )?;
            limited.aggregations_json = result.aggregations_json.take();
            limited.terminated_early = Some(true);
            *result = limited;
            return Ok(());
        }
        let exceeded_total = result.response.total_hits.value > limit;
        if !exceeded_total && result.response.hits.len() as u64 <= limit {
            result.terminated_early = Some(false);
            return Ok(());
        }
        if !request.sort.is_empty() {
            let first_ids = self.first_n_matching_ids(scope, prepared, cap, sec)?;
            if !first_ids.is_empty() {
                let ids_filter = Query::Ids(quorix_query::IdsQuery {
                    values: first_ids,
                    boost: 1.0,
                });
                let group_count = scope.group_count();
                let mut pf_units = Vec::with_capacity(group_count);
                for group in 0..group_count {
                    let target = scope.group_target(group);
                    let combined = match prepared.post_filter_query(group, target) {
                        None => ids_filter.clone(),
                        Some(pf) => Query::Bool(BoolQuery {
                            must: Vec::new(),
                            filter: vec![pf.clone(), ids_filter.clone()],
                            should: Vec::new(),
                            must_not: Vec::new(),
                            minimum_should_match: None,
                            boost: 1.0,
                        }),
                    };
                    pf_units.push(Some(combined));
                }
                let limited_targets = prepared
                    .targets
                    .iter()
                    .map(|req| SearchRequest {
                        from: 0,
                        size: cap,
                        ..req.clone()
                    })
                    .collect();
                let limited_prepared = PreparedSearch {
                    analyzers: Arc::clone(&prepared.analyzers),
                    targets: limited_targets,
                    post_filters: prepared.post_filters.clone(),
                    main_units: prepared.main_units.clone(),
                    pf_units,
                    cancel: prepared.cancel.clone(),
                };
                let limited_req = SearchRequest {
                    from: 0,
                    size: cap,
                    ..request.clone()
                };
                let mut limited = self.search_scope_with_prepared(
                    scope,
                    &limited_req,
                    &limited_prepared,
                    sec,
                    force_shard_doc,
                )?;
                limited.response.total_hits.value = limit;
                limited.aggregations_json = result.aggregations_json.take();
                *result = limited;
            }
        } else {
            if exceeded_total {
                result.response.total_hits.value = limit;
            }
            result.response.hits.truncate(cap);
            result.hit_indices.truncate(cap);
        }
        result.terminated_early = Some(true);
        Ok(())
    }

    /// Restricts `scope` to the first `limit` matching documents of each shard unit using
    /// per-segment doc-id bitsets, preserving scoring and avoiding `_id` collisions across units.
    pub(crate) fn cap_scope_to_first_n_per_unit(
        &self,
        scope: &SearchScope,
        prepared: &PreparedSearch,
        limit: usize,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<SearchScope>> {
        let TargetSnapshot {
            segments,
            readers,
            owners,
            rules,
            del_gens,
            ..
        } = scope.snapshot.as_ref();
        let (per_seg_docs, _) = self.eval_prepared_filter_docs(
            scope, prepared, segments, del_gens, owners, sec, false, None,
        )?;
        let mut allowed_per_seg: Vec<Option<Arc<quorix_common::FixedBitset>>> =
            vec![None; segments.len()];
        let mut any_exceeded = false;
        for group in 0..scope.group_count() {
            let range = scope.group_segment_range(group);
            let mut unit_count = 0usize;
            for seg_idx in range {
                let (Some(seg), Some(docs)) = (segments.get(seg_idx), per_seg_docs.get(seg_idx))
                else {
                    continue;
                };
                let max_doc = seg.effective_live_docs(sec).max_doc();
                let mut bits = quorix_common::FixedBitset::new_empty(max_doc);
                for &doc_id in docs.doc_ids(max_doc).iter() {
                    if unit_count >= limit {
                        any_exceeded = true;
                        break;
                    }
                    bits.set(doc_id);
                    unit_count += 1;
                }
                allowed_per_seg[seg_idx] = Some(Arc::new(bits));
            }
        }
        if !any_exceeded {
            return Ok(None);
        }
        let nested_paths: Vec<Arc<[Vec<String>]>> = scope
            .snapshot
            .shards
            .iter()
            .map(|shard| fallback_nested_paths(&shard.unscoped_mapping.load()))
            .collect();
        let capped_segments: Vec<Arc<dyn SegmentReader>> = readers
            .iter()
            .zip(owners)
            .zip(allowed_per_seg)
            .map(|((reader, &owner), allowed)| {
                let mut rule = rules
                    .get(owner)
                    .map(|r| (**r).clone())
                    .unwrap_or_else(|| sec.clone());
                // `RestrictedSegment` applies `allowed` only when `has_dls()` is true; `bits`
                // already intersected the user's real DLS rule via `eval_scope_filter_docs`.
                rule.dls = quorix_common::DlsFilter::Predicate {
                    expr_hash: 0,
                    raw_query_json: r#"{"match_all":{}}"#.to_owned(),
                    has_user_substitution: true,
                };
                let fallback = nested_paths
                    .get(owner)
                    .cloned()
                    .unwrap_or_else(|| Arc::from([]));
                Arc::new(
                    quorix_search::RestrictedSegment::new(reader, Arc::new(rule), allowed)
                        .with_fallback_nested_paths(fallback),
                ) as Arc<dyn SegmentReader>
            })
            .collect();
        Ok(Some(SearchScope {
            resolved: scope.resolved.clone(),
            snapshot: Arc::new(TargetSnapshot {
                segments: capped_segments,
                ..scope.snapshot.as_ref().clone()
            }),
            request_derived: Arc::clone(&scope.request_derived),
            stats_groups: scope.stats_groups.clone(),
            counted: scope.counted.clone(),
            shard_bases: scope.shard_bases.clone(),
            slice_shards: scope.slice_shards.clone(),
        }))
    }

    /// Targets and pinned segments of an open point in time; refreshes its keep-alive.
    pub fn open_pit_scope(
        &self,
        pit: &quorix_search::PitReference,
        sec: &SecurityContext,
    ) -> QuorixResult<Arc<SearchScope>> {
        self.search_contexts
            .checkout_pit_and_refresh(&pit.id, pit.keep_alive.as_deref(), sec)?;
        self.search_contexts
            .pit_attachment(&pit.id)
            .and_then(|a| a.downcast::<SearchScope>().ok())
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "pit".to_owned(),
                resource_id: pit.id.clone(),
                reason: format!("No search context found for id [{}]", pit.id),
            })
    }

    /// Keeps the segments of `scope` open for the following pages of a scroll search.
    pub(crate) fn register_scroll(
        &self,
        scope: &SearchScope,
        keep_alive: &str,
        cursor: quorix_search::ScrollCursorState,
        sec: &SecurityContext,
    ) -> QuorixResult<String> {
        self.search_contexts.register_scroll(
            Arc::new(scope.snapshot.segments.clone()),
            quorix_search::parse_keep_alive(keep_alive)?,
            cursor,
            sec,
        )
    }

    /// Clears one or more scroll contexts.
    pub fn clear_scroll_ids(
        &self,
        scroll_ids: &[String],
        sec: &SecurityContext,
    ) -> QuorixResult<quorix_search::ClearScrollResponse> {
        quorix_search::clear_scroll(&self.search_contexts, scroll_ids, sec)
    }

    /// Clears every scroll context (`/_search/scroll/_all`).
    pub fn clear_all_scroll_ids(&self) -> quorix_search::ClearScrollResponse {
        quorix_search::clear_all_scrolls(&self.search_contexts)
    }

    /// Creates a point in time that pins the refreshed segments of `resolved`.
    pub fn create_pit_snapshot(
        &self,
        resolved: ResolvedTarget,
        keep_alive: &str,
        sec: &SecurityContext,
    ) -> QuorixResult<CreatePitResponse> {
        let scope = self.open_search_scope(resolved)?;
        let created = quorix_search::create_pit(
            &self.search_contexts,
            scope.indices.clone(),
            scope.snapshot.segments.clone(),
            keep_alive,
            sec,
        )?;
        self.search_contexts
            .attach_to_pit(&created.pit_id, Arc::new(scope));
        Ok(created)
    }

    /// Deletes the specified PIT contexts.
    pub fn delete_pit_ids(
        &self,
        pit_ids: &[String],
        sec: &SecurityContext,
    ) -> QuorixResult<quorix_search::DeletePitResponse> {
        quorix_search::delete_pit(&self.search_contexts, pit_ids, sec)
    }

    /// Deletes every open PIT context (`DELETE /_search/point_in_time/_all`).
    pub fn delete_all_pit_ids(&self) -> quorix_search::DeletePitResponse {
        quorix_search::delete_all_pits(&self.search_contexts)
    }

    /// Lists all open PIT contexts (`GET /_search/point_in_time/_all`).
    pub fn list_pit_snapshots(&self) -> Vec<PitListEntry> {
        quorix_search::list_all_pits(&self.search_contexts).pits
    }

    /// Lists all open PIT contexts together with their caller attachments under one lock.
    pub fn list_pit_snapshots_with_attachments(
        &self,
    ) -> Vec<(
        quorix_search::PitSnapshotMeta,
        Option<quorix_search::SnapshotAttachment>,
    )> {
        self.search_contexts.list_pit_metadata_with_attachments()
    }

    /// Deletes every open local PIT context atomically with its caller attachment.
    pub fn delete_all_pit_ids_with_attachments(
        &self,
    ) -> Vec<(String, Option<quorix_search::SnapshotAttachment>)> {
        self.search_contexts.remove_all_pits_with_attachments()
    }
}
