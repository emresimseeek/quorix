//! Pure-Rust LTR model evaluators: Linear, XGBoost JSON, LightGBM (JSON/text), and RankLib XML.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use super::json::{LtrJson, parse_json};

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

    #[must_use]
    fn apply(self, raw: f64) -> f64 {
        match self {
            Self::Identity => raw,
            Self::BinaryLogistic => 1.0 / (1.0 + (-raw).exp()),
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
        match model_type {
            ModelType::Linear => LinearModel::parse(definition).map(Self::Linear),
            ModelType::XgboostJson => XgboostModel::parse(definition).map(Self::Xgboost),
            ModelType::LightGbm => {
                LightGbmModel::parse(definition, feature_names).map(Self::LightGbm)
            }
            ModelType::RankLib => RankLibModel::parse(definition, feature_names).map(Self::RankLib),
        }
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
                    continue;
                }
                if let Some(w) = v.as_f64() {
                    weights.insert(k.clone(), w);
                }
            }
        } else {
            return Err("linear model definition must be a JSON object".to_owned());
        }
        Ok(Self { bias, weights })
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
    fn from_json(val: &LtrJson) -> Result<Self, String> {
        if let Some(leaf) = val.get("leaf").and_then(LtrJson::as_f64) {
            return Ok(Self::Leaf(leaf));
        }
        let feature = val
            .get_str("split")
            .ok_or_else(|| "xgboost split node missing 'split' feature name".to_owned())?
            .to_owned();
        let threshold = val
            .get("split_condition")
            .and_then(LtrJson::as_f64)
            .ok_or_else(|| "xgboost split node missing numeric 'split_condition'".to_owned())?;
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
            for child in children {
                match child.get("nodeid").and_then(LtrJson::as_i64) {
                    Some(cid) if cid == yid => yes_json = child,
                    Some(cid) if cid == nid => no_json = child,
                    _ => {}
                }
            }
        }
        let missing_goes_yes = match (missing_id, no_id) {
            (Some(mid), Some(nid)) => mid != nid,
            _ => true,
        };

        Ok(Self::Split {
            feature,
            threshold,
            yes: Box::new(Self::from_json(yes_json)?),
            no: Box::new(Self::from_json(no_json)?),
            missing_goes_yes,
        })
    }

    fn eval(&self, features: &BTreeMap<String, f64>) -> f64 {
        match self {
            Self::Leaf(v) => *v,
            Self::Split {
                feature,
                threshold,
                yes,
                no,
                missing_goes_yes,
            } => {
                let next = match features.get(feature).copied() {
                    None => {
                        if *missing_goes_yes {
                            yes
                        } else {
                            no
                        }
                    }
                    Some(x) if x.is_nan() => {
                        if *missing_goes_yes {
                            yes
                        } else {
                            no
                        }
                    }
                    // XGBoost splits strictly `< threshold` go to `yes`.
                    Some(x) if x < *threshold => yes,
                    Some(_) => no,
                };
                next.eval(features)
            }
        }
    }
}

/// Ensemble of XGBoost JSON decision trees with optional `base_score` and objective.
#[derive(Debug, Clone, PartialEq)]
pub struct XgboostModel {
    pub trees: Vec<XgbNode>,
    pub base_score: f64,
    pub objective: ModelObjective,
}

impl XgboostModel {
    /// Parses either a JSON array of trees `[ { ... }, ... ]` or an object envelope
    /// `{ "trees": [...], "base_score": 0.5, "objective": "binary:logistic" }`.
    pub fn parse(definition: &str) -> Result<Self, String> {
        let json = parse_json(definition)?;
        let (tree_vals, base_score, objective) = if let Some(arr) = json.as_array() {
            (arr, 0.0, ModelObjective::Identity)
        } else if let Some(arr) = json.get("trees").and_then(LtrJson::as_array) {
            let base = json
                .get("base_score")
                .and_then(LtrJson::as_f64)
                .unwrap_or(0.0);
            let obj = ModelObjective::from_str_opt(json.get_str("objective"));
            (arr, base, obj)
        } else {
            return Err(
                "xgboost+json model must be a JSON tree array or object with 'trees'".to_owned(),
            );
        };
        if tree_vals.is_empty() {
            return Err("xgboost+json model contains no trees".to_owned());
        }
        let mut trees = Vec::with_capacity(tree_vals.len());
        for tree in tree_vals {
            trees.push(XgbNode::from_json(tree)?);
        }
        Ok(Self {
            trees,
            base_score,
            objective,
        })
    }

    /// Evaluates the ensemble across all trees and applies the objective transform.
    #[must_use]
    pub fn evaluate(&self, features: &BTreeMap<String, f64>) -> f64 {
        let mut sum = self.base_score;
        for tree in &self.trees {
            sum += tree.eval(features);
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
        match self {
            Self::Output(v) => *v,
            Self::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                let x = features.get(feature).copied().unwrap_or(0.0);
                // RankLib splits `<= threshold` go left.
                if x <= *threshold {
                    left.eval(features)
                } else {
                    right.eval(features)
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
            let mut cursor = 0usize;
            let root = parse_ranklib_node(body, &mut cursor, feature_names)?;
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
) -> Result<RankLibNode, String> {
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

            let left = parse_ranklib_node(xml, cursor, feature_names)?;
            let right = parse_ranklib_node(xml, cursor, feature_names)?;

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
