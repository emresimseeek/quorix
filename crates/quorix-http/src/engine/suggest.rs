use super::*;

impl SingleNodeEngine {
    /// Runs the `suggest` section of a search over the segments of `scope` and returns the
    /// structured response, any pre-projected completion `_source` documents (keyed by
    /// `index\0id`), and shard failures.
    pub fn suggest_step(
        &self,
        scope: &SearchScope,
        request: &quorix_search::SuggestRequest,
        source: &quorix_search::SourceFilter,
        sec: &SecurityContext,
    ) -> QuorixResult<(
        crate::engine_state::SuggestStepReply,
        Vec<ShardSearchFailure>,
    )> {
        let labels: Vec<String> = (0..scope.snapshot.segments.len())
            .map(|segment| scope.index_of_segment(segment).to_owned())
            .collect();
        let targets = &scope.indices;
        let analyzers = self.analyzers_for_targets(targets);
        let (response, failures) = if scope.has_unit_groups() {
            let mut responses = Vec::with_capacity(scope.snapshot.units.len());
            let mut unit_failures = Vec::new();
            for unit in &scope.snapshot.units {
                let unit_name = scope.indices[unit.target].clone();
                let segs = &scope.snapshot.segments[unit.segments.clone()];
                let unit_labels = vec![unit_name.clone(); segs.len()];
                let rules =
                    crate::field_rules::FieldRules::for_scope_owner(scope, sec, unit.target);
                let unit_meta = self.index_metadata_from_state(&unit_name).ok();
                let visible = unit_meta
                    .as_deref()
                    .map(|meta| rules.visible_mapping(&meta.mapping));
                let mut part = quorix_search::execute_search_suggest(
                    request,
                    segs,
                    &unit_labels,
                    &analyzers,
                    sec,
                    &|field| {
                        let mapped = visible.as_ref().map_or_else(
                            || {
                                self.field_type_for_targets(std::slice::from_ref(&unit_name), field)
                                    .is_some()
                            },
                            |v| v.as_mapping().get_field_path(field).is_some(),
                        );
                        mapped && rules.is_unmasked(field)
                    },
                    &|index, field| self.completion_field_of_index_sec(index, field, sec),
                    &|field| {
                        self.search_analyzer_for_targets(std::slice::from_ref(&unit_name), field)
                    },
                )
                .map_err(|e| match e {
                    QuorixError::ShardFailed { phase, mut failure } => {
                        failure.shard = unit.shard.key.shard;
                        QuorixError::ShardFailed { phase, failure }
                    }
                    other => QuorixError::ShardFailed {
                        phase: "query".to_owned(),
                        failure: Box::new(self.unit_failure(
                            &unit_name,
                            unit.shard.key.shard,
                            other,
                        )),
                    },
                })?;
                unit_failures.extend(
                    std::mem::take(&mut part.shard_failures)
                        .into_iter()
                        .map(|(index, cause)| {
                            self.unit_failure(&index, unit.shard.key.shard, cause)
                        }),
                );
                responses.push(part);
            }
            (
                quorix_search::merge_suggest_responses(request, responses),
                unit_failures,
            )
        } else if !scope.snapshot.rules.is_empty() && targets.len() > 1 {
            let mut responses = Vec::with_capacity(targets.len());
            let mut all_failures = Vec::new();
            for (owner, index_name) in targets.iter().enumerate() {
                let segs: Vec<Arc<dyn SegmentReader>> = scope
                    .snapshot
                    .segments
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| scope.snapshot.owners.get(*idx).copied() == Some(owner))
                    .map(|(_, seg)| Arc::clone(seg))
                    .collect();
                if segs.is_empty() {
                    continue;
                }
                let unit_labels = vec![index_name.clone(); segs.len()];
                let rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, owner);
                let idx_meta = self.index_metadata_from_state(index_name).ok();
                let visible = idx_meta
                    .as_deref()
                    .map(|meta| rules.visible_mapping(&meta.mapping));
                let mut part = quorix_search::execute_search_suggest(
                    request,
                    &segs,
                    &unit_labels,
                    &analyzers,
                    sec,
                    &|field| {
                        let mapped = visible.as_ref().map_or_else(
                            || {
                                self.field_type_for_targets(std::slice::from_ref(index_name), field)
                                    .is_some()
                            },
                            |v| v.as_mapping().get_field_path(field).is_some(),
                        );
                        mapped && rules.is_unmasked(field)
                    },
                    &|index, field| self.completion_field_of_index_sec(index, field, sec),
                    &|field| {
                        self.search_analyzer_for_targets(std::slice::from_ref(index_name), field)
                    },
                )
                .map_err(|e| self.suggest_shard_failure(std::slice::from_ref(index_name), e))?;
                all_failures.extend(
                    std::mem::take(&mut part.shard_failures)
                        .into_iter()
                        .map(|(index, cause)| self.shard_failure(&index, cause)),
                );
                responses.push(part);
            }
            (
                quorix_search::merge_suggest_responses(request, responses),
                all_failures,
            )
        } else {
            let resp = quorix_search::execute_search_suggest(
                request,
                &scope.snapshot.segments,
                &labels,
                &analyzers,
                sec,
                &|field| {
                    targets.iter().enumerate().any(|(owner, index_name)| {
                        let rules =
                            crate::field_rules::FieldRules::for_scope_owner(scope, sec, owner);
                        if !rules.is_unmasked(field) {
                            return false;
                        }
                        self.index_metadata_from_state(index_name)
                            .ok()
                            .is_some_and(|meta| {
                                rules
                                    .visible_mapping(&meta.mapping)
                                    .as_mapping()
                                    .get_field_path(field)
                                    .is_some()
                            })
                    })
                },
                &|index, field| self.completion_field_of_index_sec(index, field, sec),
                &|field| self.search_analyzer_for_targets(targets, field),
            )
            .map_err(|e| self.suggest_shard_failure(targets, e))?;
            let failures = resp
                .shard_failures
                .iter()
                .map(|(index, cause)| self.shard_failure(index, cause.clone()))
                .collect();
            (resp, failures)
        };
        let mut sources = std::collections::BTreeMap::new();
        if !matches!(source, quorix_search::SourceFilter::None) {
            for (name, entries) in &response.suggest {
                let is_completion = request
                    .suggest
                    .get(name)
                    .and_then(quorix_search::suggester_kind)
                    == Some("completion");
                if !is_completion {
                    continue;
                }
                for entry in entries {
                    for option in &entry.options {
                        if let (Some(index), Some(id)) = (&option.index, &option.id) {
                            let key = format!("{index}\0{id}");
                            if !sources.contains_key(&key)
                                && let Some(bytes) =
                                    self.projected_suggest_source(index, id, source, sec)
                                && let Ok(text) = String::from_utf8(bytes)
                            {
                                sources.insert(key, text);
                            }
                        }
                    }
                }
            }
        }
        Ok((
            crate::engine_state::SuggestStepReply {
                suggest: response.suggest,
                cutoffs: response.phrase_cutoffs,
                sources,
            },
            failures,
        ))
    }

    /// Renders a merged [`quorix_search::SuggestResponse`] using pre-projected completion
    /// `_source` JSON objects produced by the data nodes.
    ///
    /// # Errors
    ///
    /// Returns an error if the output is not valid UTF-8.
    pub fn render_suggest_json(
        request: &quorix_search::SuggestRequest,
        response: &quorix_search::SuggestResponse,
        typed_keys: bool,
        sources: &std::collections::BTreeMap<String, String>,
    ) -> QuorixResult<String> {
        let mut out = Vec::with_capacity(256);
        out.push(b'{');
        for (i, (name, entries)) in response.suggest.iter().enumerate() {
            let kind = request
                .suggest
                .get(name)
                .and_then(quorix_search::suggester_kind)
                .unwrap_or("term");
            if i > 0 {
                out.push(b',');
            }
            let key = if typed_keys {
                format!("{kind}#{name}")
            } else {
                name.clone()
            };
            crate::json_out::write_json_str(&mut out, &key);
            out.extend_from_slice(b":[");
            for (j, entry) in entries.iter().enumerate() {
                if j > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(b"{\"text\":");
                crate::json_out::write_json_str(&mut out, &entry.text);
                out.extend_from_slice(b",\"offset\":");
                crate::json_out::write_u64(&mut out, entry.offset as u64);
                out.extend_from_slice(b",\"length\":");
                crate::json_out::write_u64(&mut out, entry.length as u64);
                out.extend_from_slice(b",\"options\":[");
                for (k, option) in entry.options.iter().enumerate() {
                    if k > 0 {
                        out.push(b',');
                    }
                    let pre = match (&option.index, &option.id) {
                        (Some(index), Some(id)) => {
                            sources.get(&format!("{index}\0{id}")).map(String::as_bytes)
                        }
                        _ => None,
                    };
                    Self::write_suggest_option_raw(&mut out, kind, option, pre);
                }
                out.extend_from_slice(b"]}");
            }
            out.push(b']');
        }
        out.push(b'}');
        String::from_utf8(out).map_err(|e| QuorixError::Internal {
            reason: format!("suggest response is not valid UTF-8: {e}"),
            caused_by: None,
        })
    }

    pub(super) fn projected_suggest_source(
        &self,
        index: &str,
        id: &str,
        source: &quorix_search::SourceFilter,
        sec: &SecurityContext,
    ) -> Option<Vec<u8>> {
        let doc = self
            .get_doc_with_security(index, id, false, false, sec)
            .ok()??;
        let projected = match source {
            quorix_search::SourceFilter::Filtered { .. } => {
                quorix_search::SourceProjector::compile(source, &SecurityContext::unrestricted())
                    .ok()
                    .and_then(|p| p.project(&doc.source).ok().flatten())
            }
            _ => Some(doc.source.clone()),
        };
        projected.map(|bytes| bytes.to_vec())
    }

    /// Runs the `suggest` section of a search over the segments of `scope` and renders it as the
    /// JSON object of the response `suggest` member (`typed_keys` prefixes every name with its
    /// suggester type).
    pub fn suggest_json(
        &self,
        scope: &SearchScope,
        request: &quorix_search::SuggestRequest,
        typed_keys: bool,
        source: &quorix_search::SourceFilter,
        sec: &SecurityContext,
    ) -> QuorixResult<(String, Vec<ShardSearchFailure>)> {
        let labels: Vec<String> = (0..scope.snapshot.segments.len())
            .map(|segment| scope.index_of_segment(segment).to_owned())
            .collect();
        self.suggest_over_segments(
            &scope.indices,
            &scope.snapshot.segments,
            &labels,
            request,
            typed_keys,
            source,
            sec,
            &|field| {
                (0..scope.indices.len()).any(|owner| {
                    !crate::field_rules::FieldRules::for_scope_owner(scope, sec, owner)
                        .is_unmasked(field)
                })
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn suggest_over_segments(
        &self,
        targets: &[String],
        segments: &[Arc<dyn SegmentReader>],
        labels: &[String],
        request: &quorix_search::SuggestRequest,
        typed_keys: bool,
        source: &quorix_search::SourceFilter,
        sec: &SecurityContext,
        is_masked: &dyn Fn(&str) -> bool,
    ) -> QuorixResult<(String, Vec<ShardSearchFailure>)> {
        let analyzers = self.analyzers_for_targets(targets);
        let response = quorix_search::execute_search_suggest(
            request,
            segments,
            labels,
            &analyzers,
            sec,
            &|field| {
                self.field_type_for_targets_sec(targets, field, sec)
                    .is_some()
                    && !is_masked(field)
            },
            &|index, field| self.completion_field_of_index_sec(index, field, sec),
            &|field| self.search_analyzer_for_targets(targets, field),
        )
        .map_err(|e| self.suggest_shard_failure(targets, e))?;
        let mut out = Vec::with_capacity(256);
        out.push(b'{');
        // `suggest` is a BTreeMap, so names come out sorted exactly like OpenSearch orders them.
        for (i, (name, entries)) in response.suggest.iter().enumerate() {
            let kind = request
                .suggest
                .get(name)
                .and_then(quorix_search::suggester_kind)
                .unwrap_or("term");
            if i > 0 {
                out.push(b',');
            }
            let key = if typed_keys {
                format!("{kind}#{name}")
            } else {
                name.clone()
            };
            crate::json_out::write_json_str(&mut out, &key);
            out.extend_from_slice(b":[");
            for (j, entry) in entries.iter().enumerate() {
                if j > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(b"{\"text\":");
                crate::json_out::write_json_str(&mut out, &entry.text);
                out.extend_from_slice(b",\"offset\":");
                crate::json_out::write_u64(&mut out, entry.offset as u64);
                out.extend_from_slice(b",\"length\":");
                crate::json_out::write_u64(&mut out, entry.length as u64);
                out.extend_from_slice(b",\"options\":[");
                for (k, option) in entry.options.iter().enumerate() {
                    if k > 0 {
                        out.push(b',');
                    }
                    self.write_suggest_option(&mut out, kind, option, source, sec);
                }
                out.extend_from_slice(b"]}");
            }
            out.push(b']');
        }
        out.push(b'}');
        let json = String::from_utf8(out).map_err(|e| QuorixError::Internal {
            reason: format!("suggest response is not valid UTF-8: {e}"),
            caused_by: None,
        })?;
        let failures = response
            .shard_failures
            .into_iter()
            .map(|(index, cause)| self.shard_failure(&index, cause))
            .collect();
        Ok((json, failures))
    }

    /// Writes one suggestion option in the member order OpenSearch uses for its suggester kind.
    pub(super) fn write_suggest_option(
        &self,
        out: &mut Vec<u8>,
        kind: &str,
        option: &quorix_search::SuggestOption,
        source: &quorix_search::SourceFilter,
        sec: &SecurityContext,
    ) {
        let projected = if kind == "completion"
            && !matches!(source, quorix_search::SourceFilter::None)
            && let (Some(index), Some(id)) = (&option.index, &option.id)
        {
            self.projected_suggest_source(index, id, source, sec)
        } else {
            None
        };
        Self::write_suggest_option_raw(out, kind, option, projected.as_deref());
    }

    /// Writes one suggestion option in the member order OpenSearch uses for its suggester kind,
    /// using pre-projected `_source` bytes when present.
    pub(super) fn write_suggest_option_raw(
        out: &mut Vec<u8>,
        kind: &str,
        option: &quorix_search::SuggestOption,
        source_bytes: Option<&[u8]>,
    ) {
        use crate::json_out::{write_bool, write_f32, write_json_str, write_u64};
        out.extend_from_slice(b"{\"text\":");
        write_json_str(out, &option.text);
        if kind == "completion" {
            if let Some(index) = &option.index {
                out.extend_from_slice(b",\"_index\":");
                write_json_str(out, index);
            }
            if let Some(id) = &option.id {
                out.extend_from_slice(b",\"_id\":");
                write_json_str(out, id);
            }
            out.extend_from_slice(b",\"_score\":");
            write_f32(out, option.score);
            if let Some(bytes) = source_bytes {
                out.extend_from_slice(b",\"_source\":");
                out.extend_from_slice(bytes);
            }
            if let Some(contexts) = &option.contexts {
                out.extend_from_slice(b",\"contexts\":{");
                for (i, (name, values)) in contexts.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    write_json_str(out, name);
                    out.extend_from_slice(b":[");
                    for (j, value) in values.iter().enumerate() {
                        if j > 0 {
                            out.push(b',');
                        }
                        write_json_str(out, value);
                    }
                    out.push(b']');
                }
                out.push(b'}');
            }
        } else {
            if let Some(highlighted) = &option.highlighted {
                out.extend_from_slice(b",\"highlighted\":");
                write_json_str(out, highlighted);
            }
            out.extend_from_slice(b",\"score\":");
            write_f32(out, option.score);
            if let Some(freq) = option.freq {
                out.extend_from_slice(b",\"freq\":");
                write_u64(out, freq);
            }
            if let Some(matched) = option.collate_match {
                out.extend_from_slice(b",\"collate_match\":");
                write_bool(out, matched);
            }
        }
        out.push(b'}');
    }

    /// Completes the shard failure of a suggester with the uuid and the node of its index.
    pub(super) fn suggest_shard_failure(
        &self,
        targets: &[String],
        err: QuorixError,
    ) -> QuorixError {
        let (phase, failure) = match err {
            QuorixError::ShardFailed { phase, failure } => (phase, failure),
            QuorixError::SearchPhase {
                phase,
                reason,
                failures,
            } => {
                let failures = failures
                    .into_iter()
                    .map(|f| self.shard_failure(&f.index, *f.cause))
                    .collect();
                return QuorixError::SearchPhase {
                    phase,
                    reason,
                    failures,
                };
            }
            other => return other,
        };
        let index = if failure.index.is_empty() {
            targets.first().cloned().unwrap_or_default()
        } else {
            failure.index.clone()
        };
        QuorixError::ShardFailed {
            phase,
            failure: Box::new(self.shard_failure(&index, *failure.cause)),
        }
    }
}
