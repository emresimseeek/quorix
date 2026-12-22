//! Two-phase `sltr` rescorer and `ltr_log` feature logger.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use super::json::LtrJson;
use super::store::{DEFAULT_STORE_NAME, LtrEngine, canonical_store_name};

/// OpenSearch `rescore.query.score_mode` combination mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RescoreScoreMode {
    #[default]
    Total,
    Multiply,
    Avg,
    Max,
    Min,
}

impl RescoreScoreMode {
    /// Parses a `score_mode` string.
    #[must_use]
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.map(str::trim) {
            Some("multiply") => Self::Multiply,
            Some("avg") => Self::Avg,
            Some("max") => Self::Max,
            Some("min") => Self::Min,
            _ => Self::Total,
        }
    }

    #[must_use]
    fn combine(self, base: f64, rescore: f64, base_w: f64, rescore_w: f64) -> f64 {
        let b = base * base_w;
        let r = rescore * rescore_w;
        match self {
            Self::Total => b + r,
            Self::Multiply => b * r,
            Self::Avg => 0.5 * (b + r),
            Self::Max => b.max(r),
            Self::Min => b.min(r),
        }
    }
}

/// OpenSearch `sltr` query definition.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SltrQuery {
    pub params: BTreeMap<String, LtrJson>,
    pub model: Option<String>,
    pub featureset: Option<String>,
    pub store: Option<String>,
    pub active_features: Vec<String>,
    pub query_name: Option<String>,
}

/// Two-phase `rescore` window request wrapping an [`SltrQuery`].
#[derive(Debug, Clone, PartialEq)]
pub struct RescoreRequest {
    pub window_size: usize,
    pub query_weight: f64,
    pub rescore_query_weight: f64,
    pub score_mode: RescoreScoreMode,
    pub sltr: SltrQuery,
}

impl Default for RescoreRequest {
    fn default() -> Self {
        Self {
            window_size: 1000,
            query_weight: 0.0,
            rescore_query_weight: 1.0,
            score_mode: RescoreScoreMode::Total,
            sltr: SltrQuery::default(),
        }
    }
}

/// Specification entry inside `ext.ltr_log.log_specs`.
#[derive(Debug, Clone, PartialEq)]
pub struct LtrLogSpec {
    pub name: String,
    pub named_query: Option<String>,
    pub missing_as_zero: bool,
}

/// A search hit flowing through the two-phase `sltr` rescorer.
#[derive(Debug, Clone, PartialEq)]
pub struct LtrHit {
    pub doc_id: String,
    pub score: f64,
    pub feature_values: BTreeMap<String, f64>,
    pub fields: BTreeMap<String, LtrJson>,
}

impl LtrHit {
    /// Creates a new [`LtrHit`] with the given `doc_id`, initial BM25 `score`, and extracted features.
    #[must_use]
    pub fn new(
        doc_id: impl Into<String>,
        score: f64,
        feature_values: BTreeMap<String, f64>,
    ) -> Self {
        Self {
            doc_id: doc_id.into(),
            score,
            feature_values,
            fields: BTreeMap::new(),
        }
    }
}

/// Executes two-phase `sltr` rescoring over `hits` using the compiled feature-set cache,
/// and optionally records exact feature vectors into `fields._ltrlog`.
pub fn execute_sltr_rescore(
    engine: &LtrEngine,
    mut hits: Vec<LtrHit>,
    req: &RescoreRequest,
    log_specs: &[LtrLogSpec],
) -> Result<Vec<LtrHit>, String> {
    if hits.is_empty() {
        return Ok(hits);
    }

    let store_name = req
        .sltr
        .store
        .as_deref()
        .map(|s| canonical_store_name(Some(s)))
        .unwrap_or_else(|| DEFAULT_STORE_NAME.to_owned());

    let model = if let Some(model_name) = &req.sltr.model {
        Some(
            engine
                .get_model(&store_name, model_name)
                .ok_or_else(|| format!("model '{model_name}' not found in store '{store_name}'"))?,
        )
    } else {
        None
    };

    let featureset_name = req
        .sltr
        .featureset
        .as_deref()
        .or_else(|| model.as_ref().and_then(|m| m.feature_set_name.as_deref()));

    // Resolve and cache the compiled feature set (tracks hit/miss telemetry).
    let compiled_fs = if let Some(fs_name) = featureset_name {
        Some(engine.get_compiled_featureset(&store_name, fs_name)?)
    } else {
        None
    };

    let active_filter: Option<&[String]> = if req.sltr.active_features.is_empty() {
        None
    } else {
        Some(&req.sltr.active_features)
    };

    // Phase 1: rank by base query score descending (deterministic tie-break by doc_id).
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });

    let window = req.window_size.min(hits.len());
    let (head, tail) = hits.split_at_mut(window);

    // Phase 2: evaluate model and/or record ltr_log over the top `window_size` hits.
    for hit in head.iter_mut() {
        let mut effective_features = BTreeMap::new();
        if let Some(fs) = &compiled_fs {
            for fname in &fs.feature_names {
                if active_filter.is_some_and(|af| !af.iter().any(|x| x == fname)) {
                    continue;
                }
                if let Some(v) = hit.feature_values.get(fname).copied() {
                    effective_features.insert(fname.clone(), v);
                }
            }
        } else {
            for (k, v) in &hit.feature_values {
                if active_filter.is_some_and(|af| !af.iter().any(|x| x == k)) {
                    continue;
                }
                effective_features.insert(k.clone(), *v);
            }
        }

        if let Some(m) = &model {
            let model_score = m.compiled.evaluate(&effective_features);
            hit.score = req.score_mode.combine(
                hit.score,
                model_score,
                req.query_weight,
                req.rescore_query_weight,
            );
        }

        if !log_specs.is_empty() {
            let mut log_entries = Vec::with_capacity(log_specs.len());
            for spec in log_specs {
                let ordered_names: Vec<String> = if let Some(fs) = &compiled_fs {
                    fs.feature_names.clone()
                } else {
                    hit.feature_values.keys().cloned().collect()
                };
                let mut vec_json = Vec::with_capacity(ordered_names.len());
                for fname in ordered_names {
                    let mut pair = LtrJson::object();
                    pair.insert("name", LtrJson::string(&fname));
                    match hit.feature_values.get(&fname).copied() {
                        Some(v) => pair.insert("value", LtrJson::f64(v)),
                        None if spec.missing_as_zero => pair.insert("value", LtrJson::f64(0.0)),
                        None => {}
                    }
                    vec_json.push(pair);
                }
                let mut spec_obj = LtrJson::object();
                spec_obj.insert(&spec.name, LtrJson::Array(vec_json));
                log_entries.push(spec_obj);
            }
            hit.fields
                .insert("_ltrlog".to_owned(), LtrJson::Array(log_entries));
        }
    }

    // Re-sort the rescored window descending.
    head.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });

    let _ = tail;
    Ok(hits)
}
