//! Limits searches and reads to what the roles of the user show.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::metadata::{IndexMapping, IndexMetadata};
use quorix_common::{DlsFilter, FixedBitset, QuorixResult, SecurityContext};
use quorix_index::{QsegSegmentReader, ResolvedTarget, SegmentReader};
use quorix_query::{MatchAllQuery, Query};
use quorix_search::RestrictedSegment;

const SEARCH: &str = "indices:data/read/search";
use crate::engine::{
    DocSnapshot, SearchScope, SingleNodeEngine, TargetSnapshot, block_on_ready,
    rewrite_query_for_index,
};

impl SingleNodeEngine {
    /// Names under which roles may refer to `index`: its own name, aliases and data stream.
    pub fn access_names(&self, index: &str) -> Vec<String> {
        let state = self.metadata_store().current_state();
        let mut names = vec![index.to_owned()];
        names.extend(
            state
                .aliases
                .iter()
                .filter(|(_, bindings)| bindings.contains_key(index))
                .map(|(alias, _)| alias.to_string()),
        );
        names.extend(
            state
                .data_streams
                .iter()
                .filter(|(_, stream)| stream.backing_indices.iter().any(|b| b == index))
                .map(|(name, _)| name.to_string()),
        );
        names[1..].sort_unstable();
        names
    }

    /// The names of every index that `expression` covers. Names of missing indices are kept, so
    /// that the answer does not depend on whether they exist. Remote targets keep their
    /// `alias:pattern` prefix (with wildcard aliases expanded) so local permissions never grant
    /// access to remote indices.
    pub fn access_targets(&self, expression: Option<&str>) -> QuorixResult<Vec<Vec<String>>> {
        let mut local_parts: Vec<&str> = Vec::new();
        let mut targets: Vec<Vec<String>> = Vec::new();
        if let Some(expression) = expression {
            // Track remote aliases with left-to-right exclusion semantics (`-alias:*`).
            let mut remote_map: std::collections::BTreeMap<String, Vec<String>> =
                std::collections::BTreeMap::new();
            for part in expression
                .split(',')
                .map(str::trim)
                .filter(|p| !p.is_empty())
            {
                let bare = part.strip_prefix('-').unwrap_or(part);
                if !bare.starts_with('<')
                    && let Some((alias_pat, idx_pat)) = bare.split_once(':')
                {
                    let matched = self.remote_clusters.resolve_aliases(alias_pat);
                    if part.starts_with('-') {
                        if idx_pat == "*" {
                            for alias in matched {
                                remote_map.remove(&alias);
                            }
                        }
                        continue;
                    }
                    if matched.is_empty() {
                        targets.push(vec![part.to_owned()]);
                    } else {
                        for alias in matched {
                            remote_map
                                .entry(alias)
                                .or_default()
                                .push(idx_pat.to_owned());
                        }
                    }
                } else {
                    local_parts.push(part);
                }
            }
            for (alias, patterns) in remote_map {
                for pattern in patterns {
                    targets.push(vec![format!("{alias}:{pattern}")]);
                }
            }
        }
        let local = if expression.is_none() {
            None
        } else if local_parts.is_empty() {
            Some(String::new())
        } else {
            Some(local_parts.join(","))
        };
        if local.as_deref() != Some("") {
            targets.extend(
                self.resolve_indices(local.as_deref(), true, true)?
                    .iter()
                    .map(|index| self.access_names(index)),
            );
            for part in local_parts {
                if !part.is_empty()
                    && !part.contains('*')
                    && !part.starts_with('-')
                    && !matches!(part, "_all" | "_none")
                    && !self.target_exists(part)
                {
                    targets.push(vec![part.to_owned()]);
                }
            }
        }
        Ok(targets)
    }

    /// Whether `name` is an index, an alias or a data stream.
    pub fn target_exists(&self, name: &str) -> bool {
        let state = self.metadata_store().current_state();
        state.index_by_name(name).is_some()
            || state.alias(name).is_some()
            || state.data_stream(name).is_some()
    }

    /// Whether any target matched by `expression` has an alias filter.
    pub fn has_alias_filter(&self, expression: Option<&str>) -> QuorixResult<bool> {
        let local = match expression {
            None => None,
            Some(expr) => {
                let parts: Vec<&str> = expr
                    .split(',')
                    .map(str::trim)
                    .filter(|p| {
                        let bare = p.strip_prefix('-').unwrap_or(p);
                        !p.is_empty() && (bare.starts_with('<') || !bare.contains(':'))
                    })
                    .collect();
                if parts.is_empty() {
                    return Ok(false);
                }
                Some(parts.join(","))
            }
        };
        Ok(self
            .resolve_search_targets(local.as_deref(), true, true)?
            .has_any_filter())
    }

    /// Names of the indices of an open point in time.
    pub fn pit_access_targets(&self, id: &str) -> Vec<Vec<String>> {
        self.search_contexts()
            .pit_attachment(id)
            .and_then(|attachment| attachment.downcast::<SearchScope>().ok())
            .map(|scope| scope.indices.iter().map(|i| self.access_names(i)).collect())
            .unwrap_or_default()
    }

    pub fn skips_forbidden_indices(&self) -> bool {
        let config = self.security_config_store().get_raw("securityconfig");
        ["/dynamic", "/config/dynamic"].iter().any(|prefix| {
            config
                .pointer(&format!("{prefix}/do_not_fail_on_forbidden"))
                .and_then(serde_json::Value::as_bool)
                == Some(true)
        })
    }

    /// The context of `sec` for work on `index`: only the documents and fields that the roles of
    /// the user show there.
    pub fn index_security<'a>(
        &self,
        sec: &'a SecurityContext,
        index: &str,
    ) -> std::borrow::Cow<'a, SecurityContext> {
        std::borrow::Cow::Owned(
            crate::field_rules::FieldRules::for_index(self, sec, index).into_owned(),
        )
    }

    /// Fails when document, field or masking rules apply to an index of `expression`.
    pub fn check_no_index_rules(
        &self,
        sec: &SecurityContext,
        expression: &str,
        operation: &str,
    ) -> QuorixResult<()> {
        if sec.access.is_none() {
            return Ok(());
        }
        for names in self.access_targets(Some(expression))? {
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            if !crate::field_rules::are_names_rules_free(sec, &names) {
                return Err(quorix_common::QuorixError::Forbidden {
                    reason: format!(
                        "{operation} is not supported when FLS or DLS or Fieldmasking is activated"
                    ),
                });
            }
        }
        Ok(())
    }
}

impl SingleNodeEngine {
    /// Drops the indices that the user may not search when `do_not_fail_on_forbidden` allows it;
    /// otherwise a forbidden index fails the search.
    pub fn searchable_targets(
        &self,
        mut resolved: ResolvedTarget,
        sec: &SecurityContext,
    ) -> QuorixResult<ResolvedTarget> {
        if sec.access.is_none() {
            return Ok(resolved);
        }
        let allowed: Vec<bool> = resolved
            .indices
            .iter()
            .map(|index| self.may_search(sec, index))
            .collect();
        if allowed.iter().all(|&allowed| allowed) {
            return Ok(resolved);
        }
        if !allowed.contains(&true) || !self.skips_forbidden_indices() || resolved.has_any_filter()
        {
            return Err(sec.missing_permission(SEARCH));
        }
        let mut allowed = allowed.into_iter();
        resolved.indices.retain(|_| allowed.next() == Some(true));
        Ok(resolved)
    }

    /// Whether the user may search `index`.
    pub fn may_search(&self, sec: &SecurityContext, index: &str) -> bool {
        if sec.access.is_none() {
            return true;
        }
        let names = self.access_names(index);
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        sec.allows_index(SEARCH, &names)
    }

    /// `scope` as the user of `sec` may see it, and the context to search it with. Fails when the
    /// user may not search one of its indices.
    ///
    /// Contexts that stay open (scroll, point in time) keep the scope without the rules, so that
    /// every page is limited by the current roles.
    pub fn scope_for_user(
        &self,
        scope: Arc<SearchScope>,
        sec: &SecurityContext,
    ) -> QuorixResult<(Arc<SearchScope>, SecurityContext)> {
        if sec.access.is_some()
            && let Some(_forbidden) = scope.indices.iter().find(|i| !self.may_search(sec, i))
        {
            return Err(sec.missing_permission(SEARCH));
        }
        let (scope, sec) = self.limit_scope(scope, sec)?;
        Ok((self.with_derived_overlays(scope, &BTreeMap::new()), sec))
    }

    /// Binds the segments of `scope` to the rules that the roles of the user set for their index.
    pub fn limit_scope(
        &self,
        scope: Arc<SearchScope>,
        sec: &SecurityContext,
    ) -> QuorixResult<(Arc<SearchScope>, SecurityContext)> {
        if sec.access.is_none() {
            return Ok((scope, sec.clone()));
        }
        let rules: Vec<Arc<SecurityContext>> = scope
            .indices
            .iter()
            .map(|index| {
                Arc::new(crate::field_rules::FieldRules::for_index(self, sec, index).into_owned())
            })
            .collect();
        if rules
            .iter()
            .all(|r| crate::field_rules::FieldRules::from_resolved(r).hides_nothing())
        {
            return Ok((scope, crate::field_rules::without_rules(sec)));
        }
        let allowed = self.allowed_docs(&scope, &rules)?;
        let raw = scope.snapshot.as_ref();
        let mut segments: Vec<Arc<dyn SegmentReader>> = Vec::with_capacity(raw.readers.len());
        let nested_paths: Vec<Arc<[Vec<String>]>> = raw
            .shards
            .iter()
            .map(|shard| fallback_nested_paths(&shard.unscoped_mapping.load()))
            .collect();
        let breakers = Some(self.breakers());
        for ((reader, &owner), allowed) in raw.readers.iter().zip(&raw.owners).zip(allowed) {
            segments.push(Arc::new(
                RestrictedSegment::new(reader, Arc::clone(&rules[owner]), allowed)
                    .with_fallback_nested_paths(Arc::clone(&nested_paths[owner]))
                    .with_breakers(breakers.clone()),
            ));
        }
        let any_dls = rules.iter().any(|r| !r.dls.is_unrestricted());
        let snapshot = TargetSnapshot {
            segments,
            rules,
            ..raw.clone()
        };
        let limited = SearchScope {
            resolved: scope.resolved.clone(),
            snapshot: Arc::new(snapshot),
            request_derived: Arc::clone(&scope.request_derived),
            stats_groups: scope.stats_groups.clone(),
            counted: scope.counted.clone(),
            shard_bases: scope.shard_bases.clone(),
            slice_shards: scope.slice_shards.clone(),
        };
        Ok((
            Arc::new(limited),
            crate::field_rules::enforced_by_segments_with_dls(sec, any_dls),
        ))
    }

    /// The documents of every segment that the document rules allow; `None` for a segment of an
    /// index without such a rule.
    fn allowed_docs(
        &self,
        scope: &SearchScope,
        rules: &[Arc<SecurityContext>],
    ) -> QuorixResult<Vec<Option<Arc<FixedBitset>>>> {
        let raw = scope.snapshot.as_ref();
        if rules.iter().all(|rules| rules.dls.is_unrestricted()) {
            return Ok(vec![None; raw.readers.len()]);
        }
        let mut queries = Vec::with_capacity(rules.len());
        for (rules, shard) in rules.iter().zip(&raw.shards) {
            queries.push(match &rules.dls {
                DlsFilter::Unrestricted => Query::MatchAll(MatchAllQuery { boost: 1.0 }),
                DlsFilter::Predicate { raw_query_json, .. } => rewrite_query_for_index(
                    &quorix_query::parse_query_dsl(raw_query_json)?,
                    &shard.unscoped_mapping.load(),
                )?,
            });
        }
        // The rule itself may use fields that the user cannot see.
        let internal = SecurityContext::unrestricted();
        let cancel = quorix_common::CancellationToken::new();
        let (matches, _) = self.evaluate_filter_docs_per_segment(
            &raw.segments,
            &raw.del_gens,
            &raw.owners,
            &queries,
            &self.analyzers_for_targets(&scope.indices),
            &internal,
            false,
            &cancel,
            None,
        )?;
        Ok(matches
            .iter()
            .zip(raw.readers.iter().zip(&raw.owners))
            .map(|(matches, (reader, &owner))| {
                if rules[owner].dls.is_unrestricted() {
                    return None;
                }
                let max_doc = reader.effective_live_docs(&internal).max_doc();
                Some(with_nested_docs(reader, matches.to_bitset(max_doc)))
            })
            .collect())
    }

    /// The mapping of `index` without the fields that the user cannot see.
    pub fn visible_mapping<'a>(
        &self,
        sec: &SecurityContext,
        index: &'a IndexMetadata,
    ) -> Cow<'a, IndexMapping> {
        crate::field_rules::FieldRules::for_index(self, sec, &index.name)
            .visible_mapping_cow(&index.mapping)
    }

    /// Reads a document of an index for which the user has document, field or masking rules,
    /// restricting split indices to the routed shard unit.
    pub fn get_limited_doc_with_routing(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<DocSnapshot>> {
        let mut resolved = ResolvedTarget {
            indices: vec![index.to_owned()],
            ..ResolvedTarget::default()
        };
        let shard = self.shard_for_doc(index, id, routing)?;
        let meta = Self::lock(&shard).metadata.clone();
        if self.unit_count_for(&meta) > 1 {
            resolved.index_shards.insert(
                shard.name.clone(),
                std::collections::BTreeSet::from([shard.key.shard]),
            );
        }
        let scope = Arc::new(self.open_search_scope(resolved)?);
        let (scope, sec) = self.limit_scope(scope, sec)?;
        for segment in scope.snapshot.segments.iter().rev() {
            let Some(entry) = segment.id_primary_index(&sec).lookup(id) else {
                continue;
            };
            let ids = [entry.doc_id];
            let sources = block_on_ready(segment.fetch_stored_sources(&ids, &sec))?;
            if let Some(source) = sources.into_iter().next().flatten() {
                return Ok(Some(DocSnapshot {
                    index: index.to_owned(),
                    id: id.to_owned(),
                    version: entry.version,
                    seq_no: entry.seq_no.as_i64(),
                    primary_term: entry.primary_term.as_u64(),
                    source,
                    routing: crate::join_field::routing_of(segment.as_ref(), entry.doc_id, &sec),
                }));
            }
        }
        Ok(None)
    }
}

/// Adds the nested documents of every document in `docs`: a document rule selects whole documents.
fn with_nested_docs(segment: &QsegSegmentReader, docs: Arc<FixedBitset>) -> Arc<FixedBitset> {
    let internal = SecurityContext::unrestricted();
    let Some(blocks) = segment.block_join(&internal) else {
        return docs;
    };
    let mut all = docs.as_ref().clone();
    docs.for_each_set_bit(|doc| {
        for child in blocks.child_range(0, doc).into_iter().flatten() {
            all.set(child);
        }
    });
    Arc::new(all)
}

pub(crate) use crate::engine::fallback_nested_paths;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use quorix_common::{
        AccessPolicy, FieldMaskingRule, FlsPolicy, IndexRules, MaskingAlgorithm, Principal,
        SegmentUlid, Tenant,
    };
    use quorix_index::{
        BlockJoinWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegWriter,
        StoredFieldsWriter,
    };

    #[derive(Debug)]
    struct StaticRulePolicy(IndexRules);

    impl AccessPolicy for StaticRulePolicy {
        fn allows_cluster(&self, _: &str) -> bool {
            true
        }
        fn allows_index(&self, _: &str, _: &[&str]) -> bool {
            true
        }
        fn index_rules(&self, _: &[&str]) -> IndexRules {
            self.0.clone()
        }
        fn has_rules(&self) -> bool {
            true
        }
    }

    #[test]
    fn fallback_nested_paths_projects_legacy_nested_segment() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine
            .create_index(
                "legacy_idx",
                br#"{"mappings":{"properties":{"pay":{"type":"nested","properties":{"who":{"type":"keyword"},"iban":{"type":"keyword"},"card":{"type":"keyword"}}}}}}"#,
            )
            .expect("create index");

        // Build a segment with root doc 1 and nested child doc 0, intentionally omitting
        // `_quorix_nested_path` to match segments created before that field existed.
        let mut qseg = QsegWriter::new(SegmentUlid::from_bytes([0x44; 16]), 2).expect("writer");
        qseg.add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![
                FieldInfoEntry {
                    field_id: 1,
                    name: "pay.who".to_owned(),
                    field_type: "keyword".to_owned(),
                    ..Default::default()
                },
                FieldInfoEntry {
                    field_id: 2,
                    name: "pay.iban".to_owned(),
                    field_type: "keyword".to_owned(),
                    ..Default::default()
                },
                FieldInfoEntry {
                    field_id: 3,
                    name: "pay.card".to_owned(),
                    field_type: "keyword".to_owned(),
                    ..Default::default()
                },
            ],
        })
        .expect("field infos");
        let mut stored = StoredFieldsWriter::with_defaults();
        stored
            .append_raw_utf8(br#"{"who":"alice","iban":"DE-1","card":"4111-2222"}"#)
            .expect("child doc");
        stored
            .append_raw_utf8(br#"{"pay":[{"who":"alice","iban":"DE-1","card":"4111-2222"}]}"#)
            .expect("root doc");
        stored.finish_into_qseg(&mut qseg).expect("stored");
        let mut root_bits = FixedBitset::new_empty(2);
        root_bits.set(1);
        let bj = BlockJoinWriter::from_root_bitset(root_bits).expect("bj");
        bj.write_to_qseg(&mut qseg).expect("write bj");
        let (bytes, _) = qseg.into_bytes().expect("bytes");
        let reader = Arc::new(
            QsegSegmentReader::from_qseg(
                Arc::new(QsegReader::open_bytes(bytes).unwrap()),
                None,
                None,
            )
            .expect("segment"),
        );

        let shard = engine.shard("legacy_idx").expect("shard");
        let snapshot = TargetSnapshot {
            segments: vec![Arc::clone(&reader) as Arc<dyn SegmentReader>],
            readers: vec![Arc::clone(&reader)],
            owners: vec![0],
            shards: vec![shard],
            del_gens: vec![0],
            ulids: vec![reader.segment_ulid()],
            rules: Vec::new(),
            units: Vec::new(),
        };
        let scope = Arc::new(SearchScope {
            resolved: ResolvedTarget {
                indices: vec!["legacy_idx".to_owned()],
                ..ResolvedTarget::default()
            },
            snapshot: Arc::new(snapshot),
            request_derived: Arc::new(BTreeMap::new()),
            stats_groups: Vec::new(),
            counted: Vec::new(),
            shard_bases: BTreeMap::new(),
            slice_shards: BTreeMap::new(),
        });

        let policy = Arc::new(StaticRulePolicy(IndexRules {
            dls: DlsFilter::Unrestricted,
            fls: FlsPolicy::Exclude(vec!["pay.iban".to_owned()]),
            masking: vec![FieldMaskingRule::new("pay.card", MaskingAlgorithm::Redact)],
        }));
        let sec = SecurityContext::new(Principal::new("u"), Tenant::Global, 1).with_access(policy);
        let (limited, lim_sec) = engine.limit_scope(scope, &sec).expect("limit_scope");
        let seg = &limited.snapshot.segments[0];
        let sources = block_on_ready(seg.fetch_stored_sources(&[0], &lim_sec)).expect("fetch");
        let child_raw = sources[0].as_ref().expect("child source");
        let child: serde_json::Value = serde_json::from_slice(child_raw).expect("json");
        assert_eq!(
            child,
            serde_json::json!({"who": "alice", "card": "[REDACTED]"}),
            "nested child doc must keep permitted fields via fallback_nested_paths: {child}"
        );
    }
}
