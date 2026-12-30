//! Connects `quorix-query`'s `sltr` query and `ext.ltr_log` fetch extension to the live
//! `LtrEngine` stored inside `quorix-plugins`.

use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_query::dsl::Query;
use quorix_query::sltr::{SltrQuery, SltrResolver};
use quorix_search::{FieldValue, SearchRequest};

use crate::engine::{EngineSearchResult, SearchScope, SingleNodeEngine};
use crate::sax::ArenaValue;

/// One entry of `ext.ltr_log.log_specs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpLtrLogSpec {
    /// Optional logger name emitted under `fields._ltrlog`.
    pub name: Option<String>,
    /// Named `sltr` query (`_name`) to log.
    pub named_query: Option<String>,
    /// Index into top-level `rescore` clauses to log.
    pub rescore_index: Option<usize>,
    /// Emit `0.0` instead of omitting `"value"` when a feature does not match.
    pub missing_as_zero: bool,
}

impl HttpLtrLogSpec {
    /// Output key matching OpenSearch `LoggingSearchExtBuilder.LogSpec.getLoggerName()`.
    #[must_use]
    pub fn logger_name(&self) -> String {
        if let Some(name) = &self.name {
            return name.clone();
        }
        if let Some(named) = &self.named_query {
            return named.clone();
        }
        format!("rescore[{}]", self.rescore_index.unwrap_or(0))
    }
}

/// Parses `ext.ltr_log` according to OpenSearch 3.10.1.0 `LoggingSearchExtBuilder`.
///
/// # Errors
///
/// Returns `QuorixError::Parsing` on missing/empty `log_specs`, invalid field types, unknown
/// keys, or a spec missing both `named_query` and `rescore_index`.
pub fn parse_ltr_log_ext(value: &ArenaValue<'_>) -> QuorixResult<Vec<HttpLtrLogSpec>> {
    let parse_err = |reason: String| QuorixError::Parsing {
        reason,
        line: None,
        col: None,
        caused_by: None,
    };
    let ArenaValue::Object(obj) = value else {
        return Err(parse_err("[ltr_log] must be an object".to_owned()));
    };
    let mut specs = Vec::new();
    let mut saw_log_specs = false;
    for entry in obj.iter() {
        match entry.key {
            "log_specs" => {
                saw_log_specs = true;
                let ArenaValue::Array(items) = &entry.value else {
                    return Err(parse_err(
                        "[ltr_log] failed to parse field [log_specs]".to_owned(),
                    ));
                };
                for item in items.iter() {
                    specs.push(parse_log_spec(item)?);
                }
            }
            other => {
                return Err(parse_err(format!("[ltr_log] unknown field [{other}]")));
            }
        }
    }
    if !saw_log_specs || specs.is_empty() {
        return Err(parse_err(
            "[ltr_log] should define at least one [log_specs]".to_owned(),
        ));
    }
    Ok(specs)
}

fn parse_log_spec(value: &ArenaValue<'_>) -> QuorixResult<HttpLtrLogSpec> {
    let parse_err = |reason: String| QuorixError::Parsing {
        reason,
        line: None,
        col: None,
        caused_by: None,
    };
    let ArenaValue::Object(obj) = value else {
        return Err(parse_err(
            "[ltr_log] failed to parse field [log_specs]".to_owned(),
        ));
    };
    let mut name = None;
    let mut named_query = None;
    let mut rescore_index = None;
    let mut missing_as_zero = false;
    for entry in obj.iter() {
        match entry.key {
            "name" => {
                let s = entry.value.as_str().ok_or_else(|| {
                    parse_err("[ltr_log] failed to parse field [name]".to_owned())
                })?;
                name = Some(s.to_owned());
            }
            "named_query" => {
                let s = entry.value.as_str().ok_or_else(|| {
                    parse_err("[ltr_log] failed to parse field [named_query]".to_owned())
                })?;
                named_query = Some(s.to_owned());
            }
            "rescore_index" => {
                let ArenaValue::Number(num) = &entry.value else {
                    return Err(parse_err(
                        "[ltr_log] failed to parse field [rescore_index]".to_owned(),
                    ));
                };
                let idx = num.as_i64().ok_or_else(|| {
                    parse_err("[ltr_log] failed to parse field [rescore_index]".to_owned())
                })?;
                if idx < 0 {
                    return Err(parse_err(
                        "[rescore_index] must be a non-negative integer.".to_owned(),
                    ));
                }
                rescore_index = Some(idx as usize);
            }
            "missing_as_zero" => match &entry.value {
                ArenaValue::Bool(b) => missing_as_zero = *b,
                ArenaValue::Str(s) if *s == "true" => missing_as_zero = true,
                ArenaValue::Str(s) if *s == "false" => missing_as_zero = false,
                _ => {
                    return Err(parse_err(
                        "[ltr_log] failed to parse field [missing_as_zero]".to_owned(),
                    ));
                }
            },
            other => {
                return Err(parse_err(format!(
                    "[ltr_log] failed to parse field [log_specs]: unknown field [{other}]"
                )));
            }
        }
    }
    if named_query.is_none() && rescore_index.is_none() {
        return Err(parse_err(
            "Either [named_query] or [rescore_index] must be set.".to_owned(),
        ));
    }
    Ok(HttpLtrLogSpec {
        name,
        named_query,
        rescore_index,
        missing_as_zero,
    })
}

/// Returns a [`SltrResolver`] backed by `engine`'s shared LTR store when `plugin-ltr` is enabled.
#[must_use]
pub fn resolver_for(
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
) -> Option<Arc<dyn SltrResolver>> {
    #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
    {
        Some(Arc::new(imp::HttpSltrResolver {
            ltr_engine: Arc::clone(&engine.ltr_engine),
            sec: sec.clone(),
        }))
    }
    #[cfg(not(any(feature = "all-plugins", feature = "plugin-ltr")))]
    {
        let _ = (engine, sec);
        None
    }
}

/// Evaluates `ext.ltr_log.log_specs` on the returned hits and attaches `fields._ltrlog`.
///
/// # Errors
///
/// Returns an error if evaluating a feature query fails.
pub fn populate_ltr_logs(
    engine: &SingleNodeEngine,
    scope: &SearchScope,
    specs: &[HttpLtrLogSpec],
    request: &SearchRequest,
    parsed_sltr: &[SltrQuery],
    result: &mut EngineSearchResult,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    if specs.is_empty() || result.response.hits.is_empty() {
        return Ok(());
    }
    // Resolve each log spec to (logger_name, SltrQuery, missing_as_zero).
    let mut resolved: Vec<(String, SltrQuery, bool)> = Vec::new();
    for spec in specs {
        let sltr = if let Some(nq) = &spec.named_query {
            parsed_sltr
                .iter()
                .find(|q| q.name.as_deref() == Some(nq.as_str()))
                .cloned()
        } else if let Some(idx) = spec.rescore_index {
            request
                .rescore
                .get(idx)
                .and_then(|clause| match &clause.query {
                    Query::Sltr(q) => Some(q.clone()),
                    _ => None,
                })
        } else {
            None
        };
        if let Some(q) = sltr {
            resolved.push((spec.logger_name(), q, spec.missing_as_zero));
        }
    }
    if resolved.is_empty() {
        return Ok(());
    }

    let analyzers = engine.analyzers_for_targets(&scope.indices);
    let cancel = quorix_common::CancellationToken::new();
    let mut per_hit: Vec<Vec<FieldValue>> = vec![Vec::new(); result.response.hits.len()];

    let mut by_group: std::collections::BTreeMap<usize, Vec<(usize, usize, u32)>> =
        std::collections::BTreeMap::new();
    let group_count = scope.group_count();
    for (hit_pos, hit) in result.response.hits.iter().enumerate() {
        let group = (0..group_count)
            .find(|&g| scope.group_segment_range(g).contains(&hit.segment_index))
            .unwrap_or(0);
        by_group
            .entry(group)
            .or_default()
            .push((hit_pos, hit.segment_index, hit.doc_id));
    }

    for (group_idx, group) in by_group {
        let target = scope.group_target(group_idx);
        let Some(shard) = scope.snapshot.shards.get(target) else {
            continue;
        };
        let mapping = shard.unscoped_mapping.load();
        let range = scope.group_segment_range(group_idx);
        let seg_refs: Vec<&dyn quorix_index::SegmentReader> = scope.snapshot.segments
            [range.clone()]
        .iter()
        .map(AsRef::as_ref)
        .collect();
        let docs: Vec<(usize, u32)> = group
            .iter()
            .map(|&(_, segment, doc_id)| (segment - range.start, doc_id))
            .collect();
        let rules = crate::field_rules::FieldRules::for_scope_owner(scope, sec, target);
        for (logger_name, sltr, missing_as_zero) in &resolved {
            let breakers = engine.breaker_registry();
            let rewritten = sltr.try_map_queries(|fq| {
                let fq = engine.resolve_terms_lookups(fq, sec)?;
                let mut fq = crate::engine::rewrite_query_for_index_with_rules(
                    &fq,
                    &mapping,
                    Some(rules.as_security_context()),
                )?;
                engine.rewrite_index_field(scope, target, &mut fq, sec)?;
                let visible = rules.visible_mapping(&mapping);
                let fq = engine.rewrite_neural_for_search_with_mapping_and_analyzers(
                    &fq,
                    Some(visible.as_mapping()),
                    Some(&analyzers),
                    false,
                )?;
                quorix_query::rewrite_knn_on_shard(
                    fq,
                    &quorix_query::KnnRewriteContext {
                        segments: &seg_refs,
                        sec,
                        analyzers: &analyzers,
                        cancel: &cancel,
                        breakers: Some(&breakers),
                        keep_explain_meta: false,
                        index_ef_search: None,
                    },
                )
            })?;
            let matrix = quorix_query::exec::PreparedShardPlan::eval_sltr_features(
                &rewritten, &seg_refs, &docs, sec, &analyzers, &cancel,
            )?;
            for (&(hit_pos, _, _), row) in group.iter().zip(matrix) {
                let mut entries = Vec::with_capacity(rewritten.model.features.len());
                for (feat, val) in rewritten.model.features.iter().zip(row) {
                    let mut pair = Vec::with_capacity(2);
                    pair.push(("name".to_owned(), FieldValue::Keyword(feat.name.clone())));
                    if !val.is_nan() {
                        pair.push((
                            "value".to_owned(),
                            FieldValue::F64(crate::fetch_fields::shortest_f32(f64::from(val))),
                        ));
                    } else if *missing_as_zero {
                        pair.push(("value".to_owned(), FieldValue::F64(0.0)));
                    }
                    entries.push(FieldValue::Map(pair));
                }
                per_hit[hit_pos].push(FieldValue::Map(vec![(
                    logger_name.clone(),
                    FieldValue::Array(entries),
                )]));
            }
        }
    }

    for (hit, logs) in result.response.hits.iter_mut().zip(per_hit) {
        if !logs.is_empty() {
            hit.fields
                .entry("_ltrlog".to_owned())
                .or_default()
                .extend(logs);
        }
    }
    Ok(())
}

#[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
mod imp {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use quorix_common::{QuorixError, QuorixResult, SecurityContext};
    use quorix_plugins::ltr::{
        CompiledDerivedExpr, CompiledLtrEvaluator, LtrEngine, LtrJson, TemplateLanguage,
        canonical_store_name, parse_json, render_mustache_checked, store_index_name,
    };
    use quorix_query::dsl::{Query, ScriptScoreQuery};
    use quorix_query::script_exec::{ScriptParam, ScriptSpec};
    use quorix_query::sltr::{
        DerivedExpr, Ranker, SltrFeature, SltrModel, SltrRequest, SltrResolver,
    };

    const MAX_PARAMS_BYTES: usize = 256 * 1024;

    pub(super) struct HttpSltrResolver {
        pub(super) ltr_engine: Arc<LtrEngine>,
        pub(super) sec: SecurityContext,
    }

    #[derive(Debug)]
    struct EvaluatorRanker(CompiledLtrEvaluator);

    impl Ranker for EvaluatorRanker {
        fn score(&self, features: &[f32]) -> f32 {
            self.0.score(features)
        }
    }

    #[derive(Debug)]
    struct SumRanker;

    impl Ranker for SumRanker {
        fn score(&self, features: &[f32]) -> f32 {
            let mut sum = 0.0_f32;
            for &v in features {
                if !v.is_nan() {
                    sum += v;
                }
            }
            sum
        }
    }

    #[derive(Debug)]
    struct DerivedAdapter(CompiledDerivedExpr);

    impl DerivedExpr for DerivedAdapter {
        fn eval(&self, features: &[f32]) -> f32 {
            self.0.eval(features)
        }
    }

    fn query_shard_err(reason: String) -> QuorixError {
        QuorixError::QueryShard {
            reason,
            cause: None,
        }
    }

    fn authorize_read(sec: &SecurityContext) -> QuorixResult<()> {
        let roles: Vec<String> = sec
            .principal
            .roles
            .iter()
            .chain(sec.principal.backend_roles.iter())
            .map(|r| r.to_ascii_lowercase())
            .collect();
        if roles.is_empty()
            && crate::field_rules::is_unrestricted(sec)
            && sec.principal.username.is_empty()
        {
            return Ok(());
        }
        let allowed = [
            "all_access",
            "admin",
            "security_manager",
            "ltr_full_access",
            "cluster_manager",
            "read",
            "viewer",
            "ltr_read_access",
            "readonly",
            "read_only",
        ];
        if roles.iter().any(|r| allowed.contains(&r.as_str())) {
            return Ok(());
        }
        Err(QuorixError::Forbidden {
            reason: "no permissions for LTR read operation".to_owned(),
        })
    }

    fn parse_params(raw: Option<&str>) -> QuorixResult<BTreeMap<String, LtrJson>> {
        let Some(raw) = raw else {
            return Ok(BTreeMap::new());
        };
        if raw.len() > MAX_PARAMS_BYTES {
            return Err(query_shard_err(format!(
                "failed to create query: [sltr] params exceed maximum size ({MAX_PARAMS_BYTES} bytes)"
            )));
        }
        let json =
            parse_json(raw).map_err(|e| query_shard_err(format!("failed to create query: {e}")))?;
        match json {
            LtrJson::Object(map) => Ok(map),
            _ => Err(query_shard_err(
                "failed to create query: [sltr] params must be a JSON object".to_owned(),
            )),
        }
    }

    impl SltrResolver for HttpSltrResolver {
        fn resolve(&self, request: &SltrRequest) -> QuorixResult<SltrModel> {
            authorize_read(&self.sec)?;
            let store = canonical_store_name(request.store.as_deref());
            if !self.ltr_engine.store_exists(&store) {
                let idx = store_index_name(&store);
                return Err(query_shard_err(format!(
                    "failed to create query: [{idx}] IndexNotFoundException[no such index [{idx}]]"
                )));
            }

            let params_map = parse_params(request.params.as_deref())?;

            let (ranker, missing_as_zero, fs_name): (Arc<dyn Ranker>, bool, String) = if let Some(
                model_name,
            ) =
                &request.model
            {
                let stored = self
                        .ltr_engine
                        .get_model(&store, model_name)
                        .ok_or_else(|| {
                            query_shard_err(format!(
                                "failed to create query: ResourceNotFoundException[Unknown model [{model_name}]]"
                            ))
                        })?;
                let fs_name = stored
                        .feature_set_name
                        .clone()
                        .or_else(|| request.featureset.clone())
                        .ok_or_else(|| {
                            query_shard_err(format!(
                                "failed to create query: model [{model_name}] has no associated featureset"
                            ))
                        })?;
                let compiled_fs = self
                        .ltr_engine
                        .get_compiled_featureset(&store, &fs_name)
                        .map_err(|_| {
                            query_shard_err(format!(
                                "failed to create query: ResourceNotFoundException[Unknown featureset [{fs_name}]]"
                            ))
                        })?;
                let evaluator = stored
                    .compiled
                    .compile_evaluator(&compiled_fs.feature_names, &stored.feature_normalizers)
                    .map_err(|e| query_shard_err(format!("failed to create query: {e}")))?;
                (
                    Arc::new(EvaluatorRanker(evaluator)),
                    stored.compiled.missing_as_zero(),
                    fs_name,
                )
            } else if let Some(fs_name) = &request.featureset {
                (Arc::new(SumRanker), true, fs_name.clone())
            } else {
                return Err(query_shard_err(
                    "failed to create query: Either [model] or [featureset] must be set."
                        .to_owned(),
                ));
            };

            let compiled_fs = self
                .ltr_engine
                .get_compiled_featureset(&store, &fs_name)
                .map_err(|_| {
                    query_shard_err(format!(
                        "failed to create query: ResourceNotFoundException[Unknown featureset [{fs_name}]]"
                    ))
                })?;

            for name in &request.active_features {
                if !compiled_fs.feature_index.contains_key(name) {
                    return Err(query_shard_err(format!(
                        "failed to create query: Feature: [{name}] provided in active_features does not exist"
                    )));
                }
            }
            let active: Option<std::collections::HashSet<&str>> =
                if request.active_features.is_empty() {
                    None
                } else {
                    Some(request.active_features.iter().map(String::as_str).collect())
                };

            let mut features = Vec::with_capacity(compiled_fs.features.len());
            for (ord, feat) in compiled_fs.features.iter().enumerate() {
                if let Some(set) = &active
                    && !set.contains(feat.name.as_str())
                {
                    features.push(SltrFeature {
                        name: feat.name.clone(),
                        query: None,
                        derived: None,
                        is_script: false,
                    });
                    continue;
                }
                match feat.template_language {
                    TemplateLanguage::Mustache => {
                        let rendered =
                            render_mustache_checked(&feat.template, &feat.params, &params_map)
                                .map_err(|e| {
                                    query_shard_err(format!(
                                        "failed to create query: Cannot create query while parsing feature [{}]: {e}",
                                        feat.name
                                    ))
                                })?;
                        let bytes = match rendered {
                            LtrJson::String(s) => s.into_bytes(),
                            other => other.to_json_bytes(),
                        };
                        // Disable nested `sltr` resolution inside a feature query.
                        let query = quorix_query::sltr::scoped(None, || {
                            quorix_query::parse_query_dsl_bytes(&bytes)
                        })
                        .map_err(|e| {
                            query_shard_err(format!(
                                "failed to create query: Cannot create query while parsing feature [{}]: {e}",
                                feat.name
                            ))
                        })?;
                        features.push(SltrFeature {
                            name: feat.name.clone(),
                            query: Some(query),
                            derived: None,
                            is_script: false,
                        });
                    }
                    TemplateLanguage::DerivedExpression => {
                        let expr_src = feat.template.as_str().ok_or_else(|| {
                            query_shard_err(format!(
                                "failed to create query: derived_expression feature [{}] template must be a string",
                                feat.name
                            ))
                        })?;
                        let compiled = CompiledDerivedExpr::compile(
                            expr_src,
                            &compiled_fs.feature_index,
                            ord,
                            missing_as_zero,
                        )
                        .map_err(|e| {
                            query_shard_err(format!(
                                "failed to create query: Cannot create query while parsing feature [{}]: {e}",
                                feat.name
                            ))
                        })?;
                        features.push(SltrFeature {
                            name: feat.name.clone(),
                            query: None,
                            derived: Some(Arc::new(DerivedAdapter(compiled))),
                            is_script: false,
                        });
                    }
                    TemplateLanguage::Script => {
                        let spec = build_script_spec(&feat.name, &feat.template, &params_map)?;
                        let query = Query::ScriptScore(ScriptScoreQuery {
                            query: Box::new(Query::MatchAll(
                                quorix_query::dsl::MatchAllQuery::default(),
                            )),
                            script: spec,
                            min_score: None,
                            boost: 1.0,
                        });
                        features.push(SltrFeature {
                            name: feat.name.clone(),
                            query: Some(query),
                            derived: None,
                            is_script: true,
                        });
                    }
                }
            }

            Ok(SltrModel { features, ranker })
        }
    }

    fn build_script_spec(
        feature_name: &str,
        template: &LtrJson,
        request_params: &BTreeMap<String, LtrJson>,
    ) -> QuorixResult<ScriptSpec> {
        let obj = template.get("script").unwrap_or(template);
        let source = match obj {
            LtrJson::String(s) => s.clone(),
            _ => obj
                .get_str("source")
                .or_else(|| obj.get_str("inline"))
                .ok_or_else(|| {
                    query_shard_err(format!(
                        "failed to create query: script_feature [{feature_name}] missing [source]"
                    ))
                })?
                .to_owned(),
        };
        let lang = obj.get_str("lang").unwrap_or("painless").to_owned();
        let mut params = BTreeMap::new();
        if let Some(inline_params) = obj.get("params").and_then(LtrJson::as_object) {
            for (k, v) in inline_params {
                params.insert(k.clone(), ltr_json_to_script_param(v));
            }
        }
        for (k, v) in request_params {
            params.insert(k.clone(), ltr_json_to_script_param(v));
        }
        let spec = ScriptSpec {
            source,
            lang,
            params,
        };
        spec.validate().map_err(|e| {
            query_shard_err(format!(
                "failed to create query: Cannot create query while parsing feature [{feature_name}]: {e}"
            ))
        })?;
        Ok(spec)
    }

    fn ltr_json_to_script_param(val: &LtrJson) -> ScriptParam {
        match val {
            LtrJson::Null => ScriptParam::Null,
            LtrJson::Bool(b) => ScriptParam::Bool(*b),
            LtrJson::Number(n) => {
                if n.is_finite()
                    && n.fract() == 0.0
                    && *n >= i64::MIN as f64
                    && *n <= i64::MAX as f64
                {
                    ScriptParam::Int(*n as i64)
                } else {
                    ScriptParam::Float(*n)
                }
            }
            LtrJson::String(s) => ScriptParam::String(s.clone()),
            LtrJson::Array(arr) => {
                ScriptParam::Array(arr.iter().map(ltr_json_to_script_param).collect())
            }
            LtrJson::Object(map) => ScriptParam::Object(
                map.iter()
                    .map(|(k, v)| (k.clone(), ltr_json_to_script_param(v)))
                    .collect(),
            ),
        }
    }
}
