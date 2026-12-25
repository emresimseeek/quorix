//! Pure-Rust Learning to Rank (LTR) feature store, compiled feature-set cache, model evaluators
//! (Linear, XGBoost JSON, LightGBM, RankLib XML), `sltr` two-phase rescorer, `ltr_log` logger,
//! and all 47 OpenSearch 3.10.1 LTR REST operations.

#![deny(unsafe_code)]

pub mod derived;
pub mod json;
pub mod models;
pub mod rescore;
pub mod router;
pub mod store;

pub use derived::CompiledDerivedExpr;
pub use json::{LtrJson, parse_json, parse_json_body};
pub use models::{
    CompiledLtrEvaluator, FeatureNorm, LgbmDecision, LgbmNode, LgbmTree, LightGbmModel,
    LinearModel, LtrModel, MAX_FEATURES, ModelObjective, ModelType, RankLibModel, RankLibNode,
    RankLibTree, XgbNode, XgboostModel, parse_feature_normalizers,
};
pub use rescore::{
    LtrHit, LtrLogSpec, RescoreRequest, RescoreScoreMode, SltrQuery, execute_sltr_rescore,
};
pub use router::{LTR_API_OPERATIONS, LtrPluginRouter};
pub use store::{
    CompiledFeatureSet, DEFAULT_CACHE_CAPACITY, DEFAULT_STORE_NAME, FeatureDef, FeatureSetDef,
    LtrCacheStats, LtrEngine, StoredModel, TemplateLanguage, canonical_store_name, render_mustache,
    render_mustache_checked, store_index_name,
};
