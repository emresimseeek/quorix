//! Pure-Rust LTR model evaluators: Linear, XGBoost JSON, LightGBM (JSON/text), and RankLib XML.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use super::json::{LtrJson, parse_json};

/// Maximum accepted model definition size in bytes.
pub const MAX_MODEL_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of trees allowed in a decision-tree model.
pub const MAX_TREES: usize = 10_000;
/// Maximum depth allowed in a decision tree.
pub const MAX_TREE_DEPTH: usize = 128;
/// Maximum number of nodes allowed in a single decision tree.
pub const MAX_NODES_PER_TREE: usize = 100_000;
/// Maximum number of features in a feature set.
pub const MAX_FEATURES: usize = 10_000;

/// Per-feature normalization applied before scoring (OpenSearch `feature_normalizers`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FeatureNorm {
    /// `(value - mean) / std_deviation`
    Standard { mean: f32, std_deviation: f32 },
    /// `(value - minimum) / (maximum - minimum)`
    MinMax { minimum: f32, maximum: f32 },
}

impl FeatureNorm {
    /// Applies this normalizer to a single `f32` feature value.
    #[must_use]
    pub fn normalize(self, value: f32) -> f32 {
        match self {
            Self::Standard {
                mean,
                std_deviation,
            } => (value - mean) / std_deviation,
            Self::MinMax { minimum, maximum } => (value - minimum) / (maximum - minimum),
        }
    }

    /// Serializes this normalizer in OpenSearch JSON format.
    #[must_use]
    pub fn to_json(self) -> LtrJson {
        let mut outer = LtrJson::object();
        let mut inner = LtrJson::object();
        match self {
            Self::Standard {
                mean,
                std_deviation,
            } => {
                inner.insert("mean", LtrJson::f64(f64::from(mean)));
                inner.insert("standard_deviation", LtrJson::f64(f64::from(std_deviation)));
                outer.insert("standard", inner);
            }
            Self::MinMax { minimum, maximum } => {
                inner.insert("minimum", LtrJson::f64(f64::from(minimum)));
                inner.insert("maximum", LtrJson::f64(f64::from(maximum)));
                outer.insert("min_max", inner);
            }
        }
        outer
    }

    /// Parses one feature normalizer object (`{"standard": ...}` or `{"min_max": ...}`).
    pub fn from_json(val: &LtrJson) -> Result<Self, String> {
        let Some(obj) = val.as_object() else {
            return Err("feature normalizer definition must be a JSON object".to_owned());
        };
        if obj.len() != 1 {
            return Err("Multiple feature normalizers detected ".to_owned());
        }
        if let Some(std_obj) = obj.get("standard") {
            let mean = std_obj
                .get("mean")
                .and_then(LtrJson::as_f64)
                .map(|v| v as f32)
                .unwrap_or(0.0);
            let std_deviation = std_obj
                .get("standard_deviation")
                .and_then(LtrJson::as_f64)
                .map(|v| v as f32)
                .ok_or_else(|| "standard normalizer requires [standard_deviation]".to_owned())?;
            if !mean.is_finite() || !std_deviation.is_finite() || std_deviation <= 0.0 {
                return Err(format!(
                    "Standard Deviation Must Be Positive.  You passed: {std_deviation}"
                ));
            }
            return Ok(Self::Standard {
                mean,
                std_deviation,
            });
        }
        if let Some(mm_obj) = obj.get("min_max") {
            let minimum = mm_obj
                .get("minimum")
                .and_then(LtrJson::as_f64)
                .map(|v| v as f32)
                .unwrap_or(0.0);
            let maximum = mm_obj
                .get("maximum")
                .and_then(LtrJson::as_f64)
                .map(|v| v as f32)
                .unwrap_or(f32::MAX);
            if !minimum.is_finite() || !maximum.is_finite() || minimum >= maximum {
                return Err(format!(
                    "Minimum {minimum} must be smaller than than maximum: {maximum}"
                ));
            }
            return Ok(Self::MinMax { minimum, maximum });
        }
        let key = obj.keys().next().map_or("", String::as_str);
        Err(format!("Unknown feature normalizer [{key}]"))
    }
}

/// Parses a `model.feature_normalizers` JSON object into a map keyed by feature name.
pub fn parse_feature_normalizers(val: &LtrJson) -> Result<BTreeMap<String, FeatureNorm>, String> {
    let Some(obj) = val.as_object() else {
        return Err("[feature_normalizers] must be an object".to_owned());
    };
    let mut out = BTreeMap::new();
    for (fname, spec) in obj {
        out.insert(fname.clone(), FeatureNorm::from_json(spec)?);
    }
    Ok(out)
}

/// Supported OpenSearch LTR model formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelType {
    /// Weighted linear combination (`model/linear`).
    Linear,
    /// XGBoost JSON decision tree array (`model/xgboost+json`).
    XgboostJson,
    /// LightGBM JSON or text tree dump (`model/lightgbm`).
    LightGbm,
    /// RankLib XML LambdaMART / MART / Linear ensemble (`model/ranklib`).
    RankLib,
}

impl ModelType {
    /// Parses an OpenSearch LTR model type identifier string.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim() {
            "model/linear" | "linear" => Ok(Self::Linear),
            "model/xgboost+json" | "xgboost+json" | "xgboost" => Ok(Self::XgboostJson),
            "model/lightgbm" | "lightgbm" | "lgbm" => Ok(Self::LightGbm),
            "model/ranklib" | "ranklib" => Ok(Self::RankLib),
            other => Err(format!("unsupported LTR model type: '{other}'")),
        }
    }

    /// Returns the canonical OpenSearch LTR model type string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "model/linear",
            Self::XgboostJson => "model/xgboost+json",
            Self::LightGbm => "model/lightgbm",
            Self::RankLib => "model/ranklib",
        }
    }
}

/// Objective transformation applied after summing tree predictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelObjective {
    /// Raw additive sum (`rank:pairwise`, `reg:squarederror`, etc.).
    #[default]
    Identity,
    /// Logistic sigmoid `1 / (1 + exp(-x))` (`binary:logistic`).
    BinaryLogistic,
}

impl ModelObjective {
    /// Parses an objective string.
    #[must_use]
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.map(str::trim) {
            Some("binary:logistic" | "binary" | "sigmoid") => Self::BinaryLogistic,
            _ => Self::Identity,
        }
    }

    /// Parses an XGBoost objective name matching OpenSearch 3.10.1.0 `XGBoostJsonParser`.
    pub fn parse_xgboost(name: &str) -> Result<Self, String> {
        match name.trim() {
            "binary:logitraw" | "rank:ndcg" | "rank:map" | "rank:pairwise" | "reg:linear" => {
                Ok(Self::Identity)
            }
            "binary:logistic" | "reg:logistic" => Ok(Self::BinaryLogistic),
            other => Err(format!(
                "Objective [{other}] is not a valid XGBoost objective"
            )),
        }
    }

    #[must_use]
    fn apply(self, raw: f64) -> f64 {
        match self {
            Self::Identity => raw,
            Self::BinaryLogistic => 1.0 / (1.0 + (-raw).exp()),
        }
    }

    #[must_use]
    fn apply_f32(self, raw: f32) -> f32 {
        match self {
            Self::Identity => raw,
            Self::BinaryLogistic => (1.0_f64 / (1.0_f64 + (-f64::from(raw)).exp())) as f32,
        }
    }
}

/// Compiled pure-Rust LTR model ready for exact `f64` scoring.
#[derive(Debug, Clone, PartialEq)]
pub enum LtrModel {
    Linear(LinearModel),
    Xgboost(XgboostModel),
    LightGbm(LightGbmModel),
    RankLib(RankLibModel),
}

impl LtrModel {
    /// Parses a model definition string for the given [`ModelType`].
    pub fn parse(
        model_type: ModelType,
        definition: &str,
        feature_names: &[String],
    ) -> Result<Self, String> {
        if definition.len() > MAX_MODEL_BYTES {
            return Err(format!(
                "LTR model definition exceeds maximum size ({MAX_MODEL_BYTES} bytes)"
            ));
        }
        match model_type {
            ModelType::Linear => {
                let m = LinearModel::parse(definition)?;
                if !feature_names.is_empty() {
                    m.validate_features(feature_names)?;
                }
                Ok(Self::Linear(m))
            }
            ModelType::XgboostJson => {
                let m = XgboostModel::parse(definition)?;
                if !feature_names.is_empty() {
                    m.validate_features(feature_names)?;
                }
                Ok(Self::Xgboost(m))
            }
            ModelType::LightGbm => {
                LightGbmModel::parse(definition, feature_names).map(Self::LightGbm)
            }
            ModelType::RankLib => RankLibModel::parse(definition, feature_names).map(Self::RankLib),
        }
    }

    /// Returns `true` when unmatched (`NaN`) features default to `0.0` before scoring.
    #[must_use]
    pub const fn missing_as_zero(&self) -> bool {
        match self {
            Self::Linear(_) | Self::RankLib(_) => true,
            Self::Xgboost(m) => m.missing_as_zero,
            Self::LightGbm(_) => false,
        }
    }

    /// Compiles this model and its per-feature normalizers to an ordinal-indexed `f32` evaluator.
    pub fn compile_evaluator(
        &self,
        feature_names: &[String],
        normalizers: &BTreeMap<String, FeatureNorm>,
    ) -> Result<CompiledLtrEvaluator, String> {
        let mut ord_map = BTreeMap::new();
        for (i, name) in feature_names.iter().enumerate() {
            ord_map.insert(name.as_str(), i);
        }
        let mut norm_ops = Vec::with_capacity(normalizers.len());
        for (fname, norm) in normalizers {
            let Some(&ord) = ord_map.get(fname.as_str()) else {
                return Err(format!("Feature {fname} not found in feature set"));
            };
            norm_ops.push((ord, *norm));
        }
        let inner = match self {
            Self::Linear(m) => {
                let mut weights = vec![0.0_f32; feature_names.len()];
                for (fname, w) in &m.weights {
                    let Some(&ord) = ord_map.get(fname.as_str()) else {
                        return Err(format!("Feature [{fname}] is unknown."));
                    };
                    weights[ord] = *w as f32;
                }
                CompiledInner::Linear {
                    bias: m.bias as f32,
                    weights,
                }
            }
            Self::Xgboost(m) => {
                let mut trees = Vec::with_capacity(m.trees.len());
                for root in &m.trees {
                    trees.push(compile_xgb_tree(root, &ord_map)?);
                }
                CompiledInner::Xgboost {
                    trees,
                    base_score: m.base_score as f32,
                    objective: m.objective,
                    missing_as_zero: m.missing_as_zero,
                }
            }
            Self::RankLib(RankLibModel::Ensemble(trees)) => {
                let mut compiled = Vec::with_capacity(trees.len());
                for tree in trees {
                    compiled.push((
                        tree.weight as f32,
                        compile_ranklib_tree(&tree.root, &ord_map),
                    ));
                }
                CompiledInner::RankLibEnsemble(compiled)
            }
            Self::RankLib(RankLibModel::Linear { bias, weights }) => {
                let mut dense = vec![0.0_f32; feature_names.len()];
                for (fname, w) in weights {
                    if let Some(&ord) = ord_map.get(fname.as_str()) {
                        dense[ord] = *w as f32;
                    }
                }
                CompiledInner::Linear {
                    bias: *bias as f32,
                    weights: dense,
                }
            }
            Self::LightGbm(m) => CompiledInner::LightGbm {
                model: m.clone(),
                names: feature_names.to_vec(),
            },
        };
        Ok(CompiledLtrEvaluator {
            normalizers: norm_ops,
            inner,
        })
    }

    /// Returns the canonical [`ModelType`] of this model.
    #[must_use]
    pub const fn model_type(&self) -> ModelType {
        match self {
            Self::Linear(_) => ModelType::Linear,
            Self::Xgboost(_) => ModelType::XgboostJson,
            Self::LightGbm(_) => ModelType::LightGbm,
            Self::RankLib(_) => ModelType::RankLib,
        }
    }

    /// Evaluates the model on a named feature vector map.
    #[must_use]
    pub fn evaluate(&self, features: &BTreeMap<String, f64>) -> f64 {
        match self {
            Self::Linear(m) => m.evaluate(features),
            Self::Xgboost(m) => m.evaluate(features),
            Self::LightGbm(m) => m.evaluate(features),
            Self::RankLib(m) => m.evaluate(features),
        }
    }
}

// ---------------------------------------------------------------------------
// Linear model (`model/linear`)
// ---------------------------------------------------------------------------

/// Weighted linear model: `bias + sum_i(weight_i * feature_i)`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearModel {
    pub bias: f64,
    pub weights: BTreeMap<String, f64>,
}

impl LinearModel {
    /// Parses a JSON linear model definition:
    /// `{ "weights": { "f1": 0.5, "f2": -1.2 }, "bias": 0.1 }`
    /// or OpenSearch's `{ "f1": 0.5, "f2": -1.2 }` shorthand.
    pub fn parse(definition: &str) -> Result<Self, String> {
        let json = parse_json(definition)?;
        let bias = json.get("bias").and_then(LtrJson::as_f64).unwrap_or(0.0);
        let mut weights = BTreeMap::new();
        if let Some(w_obj) = json.get("weights").and_then(LtrJson::as_object) {
            for (k, v) in w_obj {
                let w = v
                    .as_f64()
                    .ok_or_else(|| format!("linear weight for '{k}' must be numeric"))?;
                weights.insert(k.clone(), w);
            }
        } else if let Some(obj) = json.as_object() {
            for (k, v) in obj {
                if k == "bias" {
                    if v.as_f64().is_none() {
                        return Err("Expected a float for [bias]".to_owned());
                    }
                    continue;
                }
                let w = v
                    .as_f64()
                    .ok_or_else(|| format!("Expected a float but found [{k}]"))?;
                if !w.is_finite() {
                    return Err(format!("linear weight for '{k}' must be finite"));
                }
                weights.insert(k.clone(), w);
            }
        } else {
            return Err("linear model definition must be a JSON object".to_owned());
        }
        if !bias.is_finite() {
            return Err("linear bias must be finite".to_owned());
        }
        Ok(Self { bias, weights })
    }

    /// Ensures every referenced weight names a feature present in `feature_names`.
    pub fn validate_features(&self, feature_names: &[String]) -> Result<(), String> {
        for name in self.weights.keys() {
            if !feature_names.iter().any(|f| f == name) {
                return Err(format!("Feature [{name}] is unknown."));
            }
        }
        Ok(())
    }

    /// Evaluates `bias + sum(w_i * x_i)` with missing features defaulting to `0.0`.
    #[must_use]
    pub fn evaluate(&self, features: &BTreeMap<String, f64>) -> f64 {
        let mut score = self.bias;
        for (name, weight) in &self.weights {
            let x = features.get(name).copied().unwrap_or(0.0);
            let x = if x.is_nan() { 0.0 } else { x };
            score += weight * x;
        }
        score
    }
}

// ---------------------------------------------------------------------------
// XGBoost JSON model (`model/xgboost+json`)
// ---------------------------------------------------------------------------

/// A single node in an XGBoost JSON decision tree.
#[derive(Debug, Clone, PartialEq)]
pub enum XgbNode {
    Leaf(f64),
    Split {
        feature: String,
        threshold: f64,
        yes: Box<XgbNode>,
        no: Box<XgbNode>,
        missing_goes_yes: bool,
    },
}

impl XgbNode {
    fn from_json(val: &LtrJson, depth: usize, nodes: &mut usize) -> Result<Self, String> {
        if depth > MAX_TREE_DEPTH {
            return Err(format!(
                "XGBoost tree depth exceeds limit ({MAX_TREE_DEPTH})"
            ));
        }
        *nodes += 1;
        if *nodes > MAX_NODES_PER_TREE {
            return Err(format!(
                "XGBoost tree node count exceeds limit ({MAX_NODES_PER_TREE})"
            ));
        }
        if let Some(leaf) = val.get("leaf") {
            let v = leaf
                .as_f64()
                .ok_or_else(|| "xgboost leaf node requires numeric 'leaf'".to_owned())?;
            if !v.is_finite() {
                return Err("xgboost leaf value must be finite".to_owned());
            }
            return Ok(Self::Leaf(v));
        }
        let feature = val
            .get_str("split")
            .ok_or_else(|| "xgboost split node missing 'split' feature name".to_owned())?
            .to_owned();
        let threshold = val
            .get("split_condition")
            .and_then(LtrJson::as_f64)
            .ok_or_else(|| "xgboost split node missing numeric 'split_condition'".to_owned())?;
        if !threshold.is_finite() {
            return Err("xgboost split_condition must be finite".to_owned());
        }
        let yes_id = val.get("yes").and_then(LtrJson::as_i64);
        let no_id = val.get("no").and_then(LtrJson::as_i64);
        let missing_id = val.get("missing").and_then(LtrJson::as_i64);
        let children = val
            .get("children")
            .and_then(LtrJson::as_array)
            .ok_or_else(|| "xgboost split node missing 'children' array".to_owned())?;
        if children.len() < 2 {
            return Err("xgboost split node requires at least 2 children".to_owned());
        }

        let mut yes_json = &children[0];
        let mut no_json = &children[1];
        if let (Some(yid), Some(nid)) = (yes_id, no_id) {
            let mut found_yes = false;
            let mut found_no = false;
            for child in children {
                match child.get("nodeid").and_then(LtrJson::as_i64) {
                    Some(cid) if cid == yid => {
                        yes_json = child;
                        found_yes = true;
                    }
                    Some(cid) if cid == nid => {
                        no_json = child;
                        found_no = true;
                    }
                    _ => {}
                }
            }
            if !found_yes || !found_no || missing_id.is_some_and(|mid| mid != yid && mid != nid) {
                return Err(
                    "Split structure is invalid, yes, no and/or missing branches does not point to the proper children."
                        .to_owned(),
                );
            }
        }
        let missing_goes_yes = match (missing_id, yes_id) {
            (Some(mid), Some(yid)) => mid == yid,
            _ => false,
        };

        Ok(Self::Split {
            feature,
            threshold,
            yes: Box::new(Self::from_json(yes_json, depth + 1, nodes)?),
            no: Box::new(Self::from_json(no_json, depth + 1, nodes)?),
            missing_goes_yes,
        })
    }

    fn validate_features(&self, feature_names: &[String]) -> Result<(), String> {
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            if let Self::Split {
                feature, yes, no, ..
            } = node
            {
                if !feature_names.iter().any(|f| f == feature) {
                    return Err(format!("Unknown feature [{feature}]"));
                }
                stack.push(yes);
                stack.push(no);
            }
        }
        Ok(())
    }

    fn eval(&self, features: &BTreeMap<String, f64>, missing_as_zero: bool) -> f64 {
        let mut cur = self;
        loop {
            match cur {
                Self::Leaf(v) => return *v,
                Self::Split {
                    feature,
                    threshold,
                    yes,
                    no,
                    missing_goes_yes,
                } => {
                    let val = features.get(feature).copied().unwrap_or(f64::NAN);
                    let x = if val.is_nan() && missing_as_zero {
                        0.0
                    } else {
                        val
                    };
                    cur = if x.is_nan() {
                        if *missing_goes_yes { yes } else { no }
                    } else if x < *threshold {
                        yes
                    } else {
                        no
                    };
                }
            }
        }
    }
}

/// Ensemble of XGBoost JSON decision trees with optional `base_score`, `objective`, and
/// `missing_as_zero`.
#[derive(Debug, Clone, PartialEq)]
pub struct XgboostModel {
    pub trees: Vec<XgbNode>,
    pub base_score: f64,
    pub objective: ModelObjective,
    pub missing_as_zero: bool,
}

impl XgboostModel {
    /// Parses either a JSON array of trees `[ { ... }, ... ]` or an object envelope
    /// `{ "splits": [...], "objective": "binary:logistic", "missing_as_zero": false }`
    /// (also accepts `"trees"` with optional `"base_score"`).
    pub fn parse(definition: &str) -> Result<Self, String> {
        let json = parse_json(definition)?;
        let (tree_vals, base_score, objective, missing_as_zero) = if let Some(arr) = json.as_array()
        {
            (arr, 0.0, ModelObjective::Identity, false)
        } else if let Some(obj_map) = json.as_object() {
            let arr = obj_map
                .get("splits")
                .or_else(|| obj_map.get("trees"))
                .and_then(LtrJson::as_array)
                .ok_or_else(|| "XGBoost model missing required field [splits]".to_owned())?;
            let base = match obj_map.get("base_score") {
                None => 0.0,
                Some(v) => v
                    .as_f64()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| "XGBoost [base_score] must be a finite number".to_owned())?,
            };
            let objective = match obj_map.get("objective") {
                None => ModelObjective::Identity,
                Some(v) => {
                    let s = v
                        .as_str()
                        .ok_or_else(|| "XGBoost [objective] must be a string".to_owned())?;
                    ModelObjective::parse_xgboost(s)?
                }
            };
            let missing_as_zero = match obj_map.get("missing_as_zero") {
                None => false,
                Some(v) => v
                    .as_bool()
                    .ok_or_else(|| "XGBoost [missing_as_zero] must be a boolean".to_owned())?,
            };
            (arr, base, objective, missing_as_zero)
        } else {
            return Err("Expected [START_ARRAY] or [START_OBJECT]".to_owned());
        };
        if tree_vals.is_empty() {
            return Err("XGBoost model must define at lease one tree".to_owned());
        }
        if tree_vals.len() > MAX_TREES {
            return Err(format!("XGBoost tree count exceeds limit ({MAX_TREES})"));
        }
        let mut trees = Vec::with_capacity(tree_vals.len());
        for tree in tree_vals {
            let mut nodes = 0usize;
            trees.push(XgbNode::from_json(tree, 0, &mut nodes)?);
        }
        Ok(Self {
            trees,
            base_score,
            objective,
            missing_as_zero,
        })
    }

    /// Validates that every split node references a known feature in `feature_names`.
    pub fn validate_features(&self, feature_names: &[String]) -> Result<(), String> {
        for tree in &self.trees {
            tree.validate_features(feature_names)?;
        }
        Ok(())
    }

    /// Evaluates the ensemble across all trees and applies the objective transform.
    #[must_use]
    pub fn evaluate(&self, features: &BTreeMap<String, f64>) -> f64 {
        let mut sum = self.base_score;
        for tree in &self.trees {
            sum += tree.eval(features, self.missing_as_zero);
        }
        self.objective.apply(sum)
    }
}

// ---------------------------------------------------------------------------
// LightGBM model (`model/lightgbm` JSON and text dump)
// ---------------------------------------------------------------------------

/// Comparison operator used in LightGBM split nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LgbmDecision {
    Le,
    Lt,
    Ge,
    Gt,
}

impl LgbmDecision {
    fn from_str(s: &str) -> Self {
        match s.trim() {
            "<" => Self::Lt,
            ">=" => Self::Ge,
            ">" => Self::Gt,
            _ => Self::Le,
        }
    }

    fn matches(self, x: f64, threshold: f64) -> bool {
        match self {
            Self::Le => x <= threshold,
            Self::Lt => x < threshold,
            Self::Ge => x >= threshold,
            Self::Gt => x > threshold,
        }
    }
}

/// A single node in a LightGBM decision tree.
#[derive(Debug, Clone, PartialEq)]
pub enum LgbmNode {
    Leaf(f64),
    Split {
        feature: String,
        threshold: f64,
        decision: LgbmDecision,
        default_left: bool,
        left: Box<LgbmNode>,
        right: Box<LgbmNode>,
    },
}

impl LgbmNode {
    fn from_json(val: &LtrJson, feature_names: &[String]) -> Result<Self, String> {
        if let Some(leaf) = val.get("leaf_value").and_then(LtrJson::as_f64) {
            return Ok(Self::Leaf(leaf));
        }
        let feature = match val.get("split_feature") {
            Some(LtrJson::String(s)) => s.clone(),
            Some(LtrJson::Number(n)) => {
                let idx = *n as usize;
                feature_names
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| format!("f{idx}"))
            }
            _ => return Err("lightgbm split node missing 'split_feature'".to_owned()),
        };
        let threshold = val
            .get("threshold")
            .and_then(LtrJson::as_f64)
            .ok_or_else(|| "lightgbm split node missing numeric 'threshold'".to_owned())?;
        let decision = val
            .get_str("decision_type")
            .map(LgbmDecision::from_str)
            .unwrap_or(LgbmDecision::Le);
        let default_left = val
            .get("default_left")
            .and_then(LtrJson::as_bool)
            .unwrap_or(true);
        let left = val
            .get("left_child")
            .ok_or_else(|| "lightgbm split node missing 'left_child'".to_owned())?;
        let right = val
            .get("right_child")
            .ok_or_else(|| "lightgbm split node missing 'right_child'".to_owned())?;
        Ok(Self::Split {
            feature,
            threshold,
            decision,
            default_left,
            left: Box::new(Self::from_json(left, feature_names)?),
            right: Box::new(Self::from_json(right, feature_names)?),
        })
    }

    fn eval(&self, features: &BTreeMap<String, f64>) -> f64 {
        match self {
            Self::Leaf(v) => *v,
            Self::Split {
                feature,
                threshold,
                decision,
                default_left,
                left,
                right,
            } => {
                let go_left = match features.get(feature).copied() {
                    None => *default_left,
                    Some(x) if x.is_nan() => *default_left,
                    Some(x) => decision.matches(x, *threshold),
                };
                if go_left {
                    left.eval(features)
                } else {
                    right.eval(features)
                }
            }
        }
    }
}

/// LightGBM tree entry with optional shrinkage weight.
#[derive(Debug, Clone, PartialEq)]
pub struct LgbmTree {
    pub root: LgbmNode,
    pub shrinkage: f64,
}

/// Compiled LightGBM model (JSON or text dump format).
#[derive(Debug, Clone, PartialEq)]
pub struct LightGbmModel {
    pub trees: Vec<LgbmTree>,
    pub base_score: f64,
    pub objective: ModelObjective,
}

impl LightGbmModel {
    /// Parses either LightGBM JSON (`tree_info` array or bare tree array) or text dump format.
    pub fn parse(definition: &str, feature_names: &[String]) -> Result<Self, String> {
        let trimmed = definition.trim();
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            Self::parse_json(trimmed, feature_names)
        } else {
            Self::parse_text(trimmed, feature_names)
        }
    }

    fn parse_json(trimmed: &str, fallback_features: &[String]) -> Result<Self, String> {
        let json = parse_json(trimmed)?;
        let fnames: Vec<String> = json
            .get("feature_names")
            .and_then(LtrJson::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(LtrJson::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .filter(|v: &Vec<String>| !v.is_empty())
            .unwrap_or_else(|| fallback_features.to_vec());
        let base_score = json
            .get("base_score")
            .and_then(LtrJson::as_f64)
            .unwrap_or(0.0);
        let objective = ModelObjective::from_str_opt(json.get_str("objective"));

        let tree_items = if let Some(arr) = json.get("tree_info").and_then(LtrJson::as_array) {
            arr
        } else if let Some(arr) = json.get("trees").and_then(LtrJson::as_array) {
            arr
        } else if let Some(arr) = json.as_array() {
            arr
        } else {
            return Err(
                "lightgbm JSON must contain 'tree_info', 'trees', or be an array".to_owned(),
            );
        };
        if tree_items.is_empty() {
            return Err("lightgbm model contains no trees".to_owned());
        }
        let mut trees = Vec::with_capacity(tree_items.len());
        for item in tree_items {
            let shrinkage = item
                .get("shrinkage")
                .and_then(LtrJson::as_f64)
                .unwrap_or(1.0);
            let struct_val = item.get("tree_structure").unwrap_or(item);
            let root = LgbmNode::from_json(struct_val, &fnames)?;
            trees.push(LgbmTree { root, shrinkage });
        }
        Ok(Self {
            trees,
            base_score,
            objective,
        })
    }

    fn parse_text(trimmed: &str, fallback_features: &[String]) -> Result<Self, String> {
        let mut fnames: Vec<String> = fallback_features.to_vec();
        let mut objective = ModelObjective::Identity;
        let mut trees = Vec::new();
        let mut current: BTreeMap<String, String> = BTreeMap::new();
        let mut in_tree = false;

        let flush_tree = |fields: &BTreeMap<String, String>,
                          fnames: &[String],
                          out: &mut Vec<LgbmTree>|
         -> Result<(), String> {
            if fields.is_empty() {
                return Ok(());
            }
            let shrinkage = fields
                .get("shrinkage")
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(1.0);
            let leaves: Vec<f64> = fields
                .get("leaf_value")
                .ok_or_else(|| "lightgbm text tree missing leaf_value".to_owned())?
                .split_whitespace()
                .map(|s| s.parse::<f64>().map_err(|e| format!("bad leaf_value: {e}")))
                .collect::<Result<Vec<_>, _>>()?;
            let split_features: Vec<usize> = fields
                .get("split_feature")
                .map(|s| {
                    s.split_whitespace()
                        .filter_map(|t| t.parse::<usize>().ok())
                        .collect()
                })
                .unwrap_or_default();
            if split_features.is_empty() {
                let leaf = leaves.first().copied().unwrap_or(0.0);
                out.push(LgbmTree {
                    root: LgbmNode::Leaf(leaf),
                    shrinkage,
                });
                return Ok(());
            }
            let thresholds: Vec<f64> = fields
                .get("threshold")
                .ok_or_else(|| "lightgbm text tree missing threshold".to_owned())?
                .split_whitespace()
                .map(|s| s.parse::<f64>().map_err(|e| format!("bad threshold: {e}")))
                .collect::<Result<Vec<_>, _>>()?;
            let decision_types: Vec<u32> = fields
                .get("decision_type")
                .map(|s| {
                    s.split_whitespace()
                        .filter_map(|t| t.parse::<u32>().ok())
                        .collect()
                })
                .unwrap_or_default();
            let left_children: Vec<i32> = fields
                .get("left_child")
                .ok_or_else(|| "lightgbm text tree missing left_child".to_owned())?
                .split_whitespace()
                .map(|s| s.parse::<i32>().map_err(|e| format!("bad left_child: {e}")))
                .collect::<Result<Vec<_>, _>>()?;
            let right_children: Vec<i32> = fields
                .get("right_child")
                .ok_or_else(|| "lightgbm text tree missing right_child".to_owned())?
                .split_whitespace()
                .map(|s| {
                    s.parse::<i32>()
                        .map_err(|e| format!("bad right_child: {e}"))
                })
                .collect::<Result<Vec<_>, _>>()?;

            struct LgbmTextTree<'a> {
                split_features: &'a [usize],
                thresholds: &'a [f64],
                decision_types: &'a [u32],
                left_children: &'a [i32],
                right_children: &'a [i32],
                leaves: &'a [f64],
                fnames: &'a [String],
            }

            impl LgbmTextTree<'_> {
                fn build_node(&self, idx: i32) -> Result<LgbmNode, String> {
                    if idx < 0 {
                        let li = (-idx - 1) as usize;
                        let v =
                            self.leaves.get(li).copied().ok_or_else(|| {
                                format!("lightgbm leaf index out of bounds: {li}")
                            })?;
                        return Ok(LgbmNode::Leaf(v));
                    }
                    let ui = idx as usize;
                    let fidx = *self
                        .split_features
                        .get(ui)
                        .ok_or_else(|| format!("lightgbm split index out of bounds: {ui}"))?;
                    let feature = self
                        .fnames
                        .get(fidx)
                        .cloned()
                        .unwrap_or_else(|| format!("f{fidx}"));
                    let threshold = *self
                        .thresholds
                        .get(ui)
                        .ok_or_else(|| format!("lightgbm threshold index out of bounds: {ui}"))?;
                    // LightGBM bitmask: bit 1 (0x02) = default_left.
                    let dt = self.decision_types.get(ui).copied().unwrap_or(2);
                    let default_left = (dt & 2) != 0;
                    let left =
                        self.build_node(*self.left_children.get(ui).ok_or("missing left_child")?)?;
                    let right = self
                        .build_node(*self.right_children.get(ui).ok_or("missing right_child")?)?;
                    Ok(LgbmNode::Split {
                        feature,
                        threshold,
                        decision: LgbmDecision::Le,
                        default_left,
                        left: Box::new(left),
                        right: Box::new(right),
                    })
                }
            }

            let text_tree = LgbmTextTree {
                split_features: &split_features,
                thresholds: &thresholds,
                decision_types: &decision_types,
                left_children: &left_children,
                right_children: &right_children,
                leaves: &leaves,
                fnames,
            };
            let root = text_tree.build_node(0)?;
            out.push(LgbmTree { root, shrinkage });
            Ok(())
        };

        for line in trimmed.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("feature_names=") {
                fnames = rest.split_whitespace().map(ToOwned::to_owned).collect();
                continue;
            }
            if let Some(rest) = line.strip_prefix("objective=") {
                objective = ModelObjective::from_str_opt(Some(rest));
                continue;
            }
            if line.starts_with("Tree=") {
                if in_tree {
                    flush_tree(&current, &fnames, &mut trees)?;
                    current.clear();
                }
                in_tree = true;
                continue;
            }
            if in_tree {
                if line == "end of trees" {
                    flush_tree(&current, &fnames, &mut trees)?;
                    current.clear();
                    in_tree = false;
                } else if let Some((k, v)) = line.split_once('=') {
                    current.insert(k.trim().to_owned(), v.trim().to_owned());
                }
            }
        }
        if in_tree && !current.is_empty() {
            flush_tree(&current, &fnames, &mut trees)?;
        }
        if trees.is_empty() {
            return Err("lightgbm text model contains no trees".to_owned());
        }
        Ok(Self {
            trees,
            base_score: 0.0,
            objective,
        })
    }

    /// Evaluates the LightGBM ensemble.
    #[must_use]
    pub fn evaluate(&self, features: &BTreeMap<String, f64>) -> f64 {
        let mut sum = self.base_score;
        for tree in &self.trees {
            sum += tree.shrinkage * tree.root.eval(features);
        }
        self.objective.apply(sum)
    }
}

// ---------------------------------------------------------------------------
// RankLib XML model (`model/ranklib`) — LambdaMART / MART / Linear
// ---------------------------------------------------------------------------

/// A single node in a RankLib XML regression tree.
#[derive(Debug, Clone, PartialEq)]
pub enum RankLibNode {
    Output(f64),
    Split {
        feature: String,
        threshold: f64,
        left: Box<RankLibNode>,
        right: Box<RankLibNode>,
    },
}

impl RankLibNode {
    fn eval(&self, features: &BTreeMap<String, f64>) -> f64 {
        let mut cur = self;
        loop {
            match cur {
                Self::Output(v) => return *v,
                Self::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    let raw = features.get(feature).copied().unwrap_or(0.0);
                    let x = if raw.is_nan() { 0.0 } else { raw };
                    // RankLib splits `<= threshold` go left.
                    cur = if x <= *threshold { left } else { right };
                }
            }
        }
    }
}

/// Weighted regression tree inside a RankLib `<ensemble>`.
#[derive(Debug, Clone, PartialEq)]
pub struct RankLibTree {
    pub weight: f64,
    pub root: RankLibNode,
}

/// Compiled RankLib model (ensemble of weighted trees or linear regression).
#[derive(Debug, Clone, PartialEq)]
pub enum RankLibModel {
    Ensemble(Vec<RankLibTree>),
    Linear {
        bias: f64,
        weights: BTreeMap<String, f64>,
    },
}

impl RankLibModel {
    /// Parses a RankLib XML `<ensemble>` or `## LinearRegression` text format.
    pub fn parse(definition: &str, feature_names: &[String]) -> Result<Self, String> {
        let trimmed = definition.trim();
        if trimmed.contains("<ensemble") || trimmed.contains("<tree") {
            Self::parse_xml_ensemble(trimmed, feature_names)
        } else if trimmed.contains("LinearRegression") || trimmed.contains(':') {
            Self::parse_linear_text(trimmed, feature_names)
        } else {
            Err("unrecognized RankLib model format".to_owned())
        }
    }

    fn parse_xml_ensemble(xml: &str, feature_names: &[String]) -> Result<Self, String> {
        let mut pos = 0usize;
        let mut trees = Vec::new();
        while let Some(rel) = xml[pos..].find("<tree") {
            let tag_start = pos + rel;
            let tag_end = xml[tag_start..]
                .find('>')
                .map(|i| tag_start + i)
                .ok_or_else(|| "unclosed <tree> tag".to_owned())?;
            let attrs = &xml[tag_start..tag_end];
            let weight = extract_attr(attrs, "weight")
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(1.0);
            let close_rel = xml[tag_end + 1..]
                .find("</tree>")
                .ok_or_else(|| "missing </tree> closing tag".to_owned())?;
            let body = &xml[tag_end + 1..tag_end + 1 + close_rel];
            if trees.len() >= MAX_TREES {
                return Err(format!("RankLib tree count exceeds limit ({MAX_TREES})"));
            }
            let mut cursor = 0usize;
            let mut nodes = 0usize;
            let root = parse_ranklib_node(body, &mut cursor, feature_names, 0, &mut nodes)?;
            trees.push(RankLibTree { weight, root });
            pos = tag_end + 1 + close_rel + "</tree>".len();
        }
        if trees.is_empty() {
            return Err("RankLib XML ensemble contains no <tree> elements".to_owned());
        }
        Ok(Self::Ensemble(trees))
    }

    fn parse_linear_text(text: &str, feature_names: &[String]) -> Result<Self, String> {
        let mut bias = 0.0;
        let mut weights = BTreeMap::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            for token in line.split_whitespace() {
                if let Some((idx_str, val_str)) = token.split_once(':') {
                    let val = val_str
                        .parse::<f64>()
                        .map_err(|e| format!("invalid RankLib weight '{val_str}': {e}"))?;
                    let idx = idx_str
                        .parse::<usize>()
                        .map_err(|e| format!("invalid RankLib feature index '{idx_str}': {e}"))?;
                    if idx == 0 {
                        bias = val;
                    } else {
                        let name = feature_names
                            .get(idx - 1)
                            .cloned()
                            .unwrap_or_else(|| format!("f{idx}"));
                        weights.insert(name, val);
                    }
                }
            }
        }
        Ok(Self::Linear { bias, weights })
    }

    /// Evaluates the RankLib model.
    #[must_use]
    pub fn evaluate(&self, features: &BTreeMap<String, f64>) -> f64 {
        match self {
            Self::Ensemble(trees) => {
                let mut sum = 0.0;
                for tree in trees {
                    sum += tree.weight * tree.root.eval(features);
                }
                sum
            }
            Self::Linear { bias, weights } => {
                let mut sum = *bias;
                for (name, w) in weights {
                    sum += w * features.get(name).copied().unwrap_or(0.0);
                }
                sum
            }
        }
    }
}

fn extract_attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let needle = format!("{name}=\"");
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')?;
    Some(&tag[start..start + end])
}

fn parse_ranklib_node(
    xml: &str,
    cursor: &mut usize,
    feature_names: &[String],
    depth: usize,
    nodes: &mut usize,
) -> Result<RankLibNode, String> {
    if depth > MAX_TREE_DEPTH {
        return Err(format!(
            "RankLib tree depth exceeds limit ({MAX_TREE_DEPTH})"
        ));
    }
    *nodes += 1;
    if *nodes > MAX_NODES_PER_TREE {
        return Err(format!(
            "RankLib tree node count exceeds limit ({MAX_NODES_PER_TREE})"
        ));
    }
    let rest = &xml[*cursor..];
    let split_pos = rest.find("<split");
    let output_pos = rest.find("<output>");

    let is_split = match (split_pos, output_pos) {
        (Some(sp), Some(op)) => Some(sp < op),
        (Some(_), None) => Some(true),
        (None, Some(_)) => Some(false),
        (None, None) => None,
    };

    match is_split {
        Some(true) => {
            let sp = split_pos.unwrap_or(0);
            let tag_start = *cursor + sp;
            let tag_end = xml[tag_start..]
                .find('>')
                .map(|i| tag_start + i)
                .ok_or_else(|| "unclosed <split> tag".to_owned())?;
            *cursor = tag_end + 1;

            // In RankLib XML, `<split pos="left|right">` may wrap either a leaf `<output>`
            // or an internal `<feature>...<threshold>...<split>...<split>` node.
            let inner = &xml[*cursor..];
            let next_output = inner.find("<output>");
            let next_feature = inner.find("<feature>");
            let is_leaf_split = match (next_output, next_feature) {
                (Some(o), Some(f)) => o < f,
                (Some(_), None) => true,
                _ => false,
            };
            if is_leaf_split {
                let op = next_output.unwrap_or(0);
                let start = *cursor + op + "<output>".len();
                let end_rel = xml[start..]
                    .find("</output>")
                    .ok_or_else(|| "missing </output> tag".to_owned())?;
                let raw = xml[start..start + end_rel].trim();
                let val = raw
                    .parse::<f64>()
                    .map_err(|e| format!("invalid RankLib output '{raw}': {e}"))?;
                *cursor = start + end_rel + "</output>".len();
                if let Some(end_rel) = xml[*cursor..].find("</split>") {
                    *cursor += end_rel + "</split>".len();
                }
                return Ok(RankLibNode::Output(val));
            }

            let feat_raw = read_xml_tag(xml, cursor, "feature")?;
            let feature = if let Ok(idx) = feat_raw.trim().parse::<usize>() {
                // RankLib feature indices are 1-based.
                if idx >= 1 {
                    feature_names
                        .get(idx - 1)
                        .cloned()
                        .unwrap_or_else(|| format!("f{idx}"))
                } else {
                    format!("f{idx}")
                }
            } else {
                feat_raw.trim().to_owned()
            };
            let thresh_raw = read_xml_tag(xml, cursor, "threshold")?;
            let threshold = thresh_raw
                .trim()
                .parse::<f64>()
                .map_err(|e| format!("invalid RankLib threshold '{thresh_raw}': {e}"))?;

            let left = parse_ranklib_node(xml, cursor, feature_names, depth + 1, nodes)?;
            let right = parse_ranklib_node(xml, cursor, feature_names, depth + 1, nodes)?;

            // Advance past closing </split>.
            if let Some(end_rel) = xml[*cursor..].find("</split>") {
                *cursor += end_rel + "</split>".len();
            }

            Ok(RankLibNode::Split {
                feature,
                threshold,
                left: Box::new(left),
                right: Box::new(right),
            })
        }
        Some(false) => {
            let op = output_pos.unwrap_or(0);
            let start = *cursor + op + "<output>".len();
            let end_rel = xml[start..]
                .find("</output>")
                .ok_or_else(|| "missing </output> tag".to_owned())?;
            let raw = xml[start..start + end_rel].trim();
            let val = raw
                .parse::<f64>()
                .map_err(|e| format!("invalid RankLib output '{raw}': {e}"))?;
            *cursor = start + end_rel + "</output>".len();
            Ok(RankLibNode::Output(val))
        }
        None => Err("expected <split> or <output> in RankLib XML".to_owned()),
    }
}

fn read_xml_tag<'a>(xml: &'a str, cursor: &mut usize, tag: &str) -> Result<&'a str, String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let rel = xml[*cursor..]
        .find(&open)
        .ok_or_else(|| format!("missing {open} tag in RankLib XML"))?;
    let start = *cursor + rel + open.len();
    let end_rel = xml[start..]
        .find(&close)
        .ok_or_else(|| format!("missing {close} tag in RankLib XML"))?;
    *cursor = start + end_rel + close.len();
    Ok(&xml[start..start + end_rel])
}

// ---------------------------------------------------------------------------
// Ordinal-indexed `f32` evaluator used by `sltr` search execution
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum FlatXgbNode {
    Leaf(f32),
    Split {
        feature: usize,
        threshold: f32,
        yes: usize,
        no: usize,
        missing_goes_yes: bool,
    },
}

#[derive(Debug, Clone)]
enum FlatRankLibNode {
    Output(f32),
    Split {
        feature: Option<usize>,
        threshold: f32,
        left: usize,
        right: usize,
    },
}

#[derive(Debug, Clone)]
enum CompiledInner {
    Linear {
        bias: f32,
        weights: Vec<f32>,
    },
    Xgboost {
        trees: Vec<Vec<FlatXgbNode>>,
        base_score: f32,
        objective: ModelObjective,
        missing_as_zero: bool,
    },
    RankLibEnsemble(Vec<(f32, Vec<FlatRankLibNode>)>),
    LightGbm {
        model: LightGbmModel,
        names: Vec<String>,
    },
}

/// Ordinal-indexed `f32` evaluator that scores feature slices without allocations for Linear,
/// XGBoost, and RankLib models.
#[derive(Debug, Clone)]
pub struct CompiledLtrEvaluator {
    normalizers: Vec<(usize, FeatureNorm)>,
    inner: CompiledInner,
}

impl CompiledLtrEvaluator {
    /// Scores a feature slice indexed by feature-set ordinal. Unmatched features are `f32::NAN`.
    #[must_use]
    pub fn score(&self, features: &[f32]) -> f32 {
        let mut owned;
        let vals: &[f32] = if self.normalizers.is_empty() {
            features
        } else {
            owned = features.to_vec();
            for &(ord, norm) in &self.normalizers {
                if let Some(slot) = owned.get_mut(ord) {
                    *slot = norm.normalize(*slot);
                }
            }
            &owned
        };
        match &self.inner {
            CompiledInner::Linear { bias, weights } => {
                let mut sum = *bias;
                for (i, w) in weights.iter().enumerate() {
                    let x = vals.get(i).copied().unwrap_or(0.0);
                    if !x.is_nan() {
                        sum += *w * x;
                    }
                }
                sum
            }
            CompiledInner::Xgboost {
                trees,
                base_score,
                objective,
                missing_as_zero,
            } => {
                let mut sum = *base_score;
                for nodes in trees {
                    let mut idx = 0usize;
                    while let Some(node) = nodes.get(idx) {
                        match *node {
                            FlatXgbNode::Leaf(v) => {
                                sum += v;
                                break;
                            }
                            FlatXgbNode::Split {
                                feature,
                                threshold,
                                yes,
                                no,
                                missing_goes_yes,
                            } => {
                                let raw = vals.get(feature).copied().unwrap_or(f32::NAN);
                                let x = if raw.is_nan() && *missing_as_zero {
                                    0.0
                                } else {
                                    raw
                                };
                                idx = if x.is_nan() {
                                    if missing_goes_yes { yes } else { no }
                                } else if x < threshold {
                                    yes
                                } else {
                                    no
                                };
                            }
                        }
                    }
                }
                objective.apply_f32(sum)
            }
            CompiledInner::RankLibEnsemble(trees) => {
                let mut sum = 0.0_f32;
                for (weight, nodes) in trees {
                    let mut idx = 0usize;
                    while let Some(node) = nodes.get(idx) {
                        match *node {
                            FlatRankLibNode::Output(v) => {
                                sum += *weight * v;
                                break;
                            }
                            FlatRankLibNode::Split {
                                feature,
                                threshold,
                                left,
                                right,
                            } => {
                                let raw = feature.and_then(|f| vals.get(f).copied()).unwrap_or(0.0);
                                let x = if raw.is_nan() { 0.0 } else { raw };
                                idx = if x <= threshold { left } else { right };
                            }
                        }
                    }
                }
                sum
            }
            CompiledInner::LightGbm { model, names } => {
                let mut map = BTreeMap::new();
                for (i, name) in names.iter().enumerate() {
                    if let Some(&v) = vals.get(i)
                        && !v.is_nan()
                    {
                        map.insert(name.clone(), f64::from(v));
                    }
                }
                model.evaluate(&map) as f32
            }
        }
    }
}

fn compile_xgb_tree(
    root: &XgbNode,
    ord_map: &BTreeMap<&str, usize>,
) -> Result<Vec<FlatXgbNode>, String> {
    let mut out = Vec::new();
    let mut stack: Vec<(&XgbNode, Option<(usize, bool)>)> = vec![(root, None)];
    while let Some((node, parent)) = stack.pop() {
        let idx = out.len();
        if let Some((pidx, is_yes)) = parent
            && let Some(FlatXgbNode::Split { yes, no, .. }) = out.get_mut(pidx)
        {
            if is_yes {
                *yes = idx;
            } else {
                *no = idx;
            }
        }
        match node {
            XgbNode::Leaf(v) => out.push(FlatXgbNode::Leaf(*v as f32)),
            XgbNode::Split {
                feature,
                threshold,
                yes,
                no,
                missing_goes_yes,
            } => {
                let &ord = ord_map
                    .get(feature.as_str())
                    .ok_or_else(|| format!("Unknown feature [{feature}]"))?;
                out.push(FlatXgbNode::Split {
                    feature: ord,
                    threshold: *threshold as f32,
                    yes: 0,
                    no: 0,
                    missing_goes_yes: *missing_goes_yes,
                });
                stack.push((no, Some((idx, false))));
                stack.push((yes, Some((idx, true))));
            }
        }
    }
    Ok(out)
}

fn compile_ranklib_tree(
    root: &RankLibNode,
    ord_map: &BTreeMap<&str, usize>,
) -> Vec<FlatRankLibNode> {
    let mut out = Vec::new();
    let mut stack: Vec<(&RankLibNode, Option<(usize, bool)>)> = vec![(root, None)];
    while let Some((node, parent)) = stack.pop() {
        let idx = out.len();
        if let Some((pidx, is_left)) = parent
            && let Some(FlatRankLibNode::Split { left, right, .. }) = out.get_mut(pidx)
        {
            if is_left {
                *left = idx;
            } else {
                *right = idx;
            }
        }
        match node {
            RankLibNode::Output(v) => out.push(FlatRankLibNode::Output(*v as f32)),
            RankLibNode::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                let ord = ord_map.get(feature.as_str()).copied();
                out.push(FlatRankLibNode::Split {
                    feature: ord,
                    threshold: *threshold as f32,
                    left: 0,
                    right: 0,
                });
                stack.push((right, Some((idx, false))));
                stack.push((left, Some((idx, true))));
            }
        }
    }
    out
}
