//! LTR feature stores, compiled feature-set cache, validation, and cache/node stats.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, RwLock};

use super::json::LtrJson;
use super::models::{FeatureNorm, LtrModel, MAX_FEATURES, ModelType};

/// Maximum serialized size of a single feature definition.
pub const MAX_FEATURE_DEF_BYTES: usize = 256 * 1024;
/// Maximum rendered template output size in bytes.
pub const MAX_TEMPLATE_RENDER_BYTES: usize = 1024 * 1024;

mod state;

/// Internal key for the default LTR store (`/_ltr`).
pub const DEFAULT_STORE_NAME: &str = "_default";

/// Default maximum number of entries held in the compiled feature-set cache.
pub const DEFAULT_CACHE_CAPACITY: usize = 256;

/// Maps an optional store name to the canonical internal store key.
#[must_use]
pub fn canonical_store_name(store: Option<&str>) -> String {
    match store.map(str::trim) {
        None | Some("") | Some("_default") => DEFAULT_STORE_NAME.to_owned(),
        Some(name) => name.to_owned(),
    }
}

/// Returns the OpenSearch index name backing a store (`".ltrstore"` or `".ltrstore_{name}"`).
#[must_use]
pub fn store_index_name(store: &str) -> String {
    if store == DEFAULT_STORE_NAME {
        ".ltrstore".to_owned()
    } else {
        format!(".ltrstore_{store}")
    }
}

/// Supported LTR feature template languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TemplateLanguage {
    #[default]
    Mustache,
    DerivedExpression,
    Script,
}

impl TemplateLanguage {
    #[must_use]
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.map(str::trim) {
            Some("derived_expression") => Self::DerivedExpression,
            Some("script_feature" | "script" | "painless") => Self::Script,
            _ => Self::Mustache,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mustache => "mustache",
            Self::DerivedExpression => "derived_expression",
            Self::Script => "script_feature",
        }
    }
}

/// A single LTR feature definition stored in a feature store.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureDef {
    pub name: String,
    pub params: Vec<String>,
    pub template_language: TemplateLanguage,
    pub template: LtrJson,
}

impl FeatureDef {
    /// Parses a feature definition from JSON (`{ "name": "...", "params": [...], "template": ... }`).
    pub fn from_json(json: &LtrJson, fallback_name: Option<&str>) -> Result<Self, String> {
        let obj = json.get("feature").unwrap_or(json);
        let name = obj
            .get_str("name")
            .or(fallback_name)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "feature definition requires non-empty 'name'".to_owned())?
            .to_owned();
        let params: Vec<String> = obj
            .get("params")
            .and_then(LtrJson::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(LtrJson::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let template_language = TemplateLanguage::from_str_opt(obj.get_str("template_language"));
        let template = obj
            .get("template")
            .cloned()
            .ok_or_else(|| format!("feature '{name}' requires a 'template' field"))?;
        if template.to_json_string().len() > MAX_FEATURE_DEF_BYTES {
            return Err(format!(
                "feature '{name}' template exceeds maximum size ({MAX_FEATURE_DEF_BYTES} bytes)"
            ));
        }
        Ok(Self {
            name,
            params,
            template_language,
            template,
        })
    }

    /// Renders `self.template` by substituting `{{param}}` mustache placeholders.
    #[must_use]
    pub fn substitute_params(&self, params: &BTreeMap<String, LtrJson>) -> LtrJson {
        substitute_json(&self.template, params)
    }

    /// Serializes this feature definition to JSON.
    #[must_use]
    pub fn to_json(&self) -> LtrJson {
        let mut obj = LtrJson::object();
        obj.insert("name", LtrJson::string(&self.name));
        obj.insert(
            "params",
            LtrJson::Array(self.params.iter().map(LtrJson::string).collect()),
        );
        obj.insert(
            "template_language",
            LtrJson::string(self.template_language.as_str()),
        );
        obj.insert("template", self.template.clone());
        obj
    }
}

fn substitute_json(val: &LtrJson, params: &BTreeMap<String, LtrJson>) -> LtrJson {
    match val {
        LtrJson::String(s) => LtrJson::String(render_mustache(s, params)),
        LtrJson::Array(arr) => LtrJson::Array(
            arr.iter()
                .map(|item| substitute_json(item, params))
                .collect(),
        ),
        LtrJson::Object(map) => {
            let mut out = BTreeMap::new();
            for (k, v) in map {
                out.insert(k.clone(), substitute_json(v, params));
            }
            LtrJson::Object(out)
        }
        other => other.clone(),
    }
}

/// Replaces `{{key}}` placeholders in `template` using stringified values from `params`.
#[must_use]
pub fn render_mustache(template: &str, params: &BTreeMap<String, LtrJson>) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find("{{") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        if let Some(close) = after_open.find("}}") {
            let key = after_open[..close].trim();
            if let Some(val) = params.get(key) {
                match val {
                    LtrJson::String(s) => out.push_str(s),
                    other => out.push_str(&other.to_json_string()),
                }
            } else {
                out.push_str("{{");
                out.push_str(&after_open[..close]);
                out.push_str("}}");
            }
            rest = &after_open[close + 2..];
        } else {
            out.push_str("{{");
            rest = after_open;
        }
    }
    out.push_str(rest);
    out
}

/// Renders `template` with `params`, verifying required parameters and escaping string values
/// inside JSON templates. Enforces [`MAX_TEMPLATE_RENDER_BYTES`].
pub fn render_mustache_checked(
    template: &LtrJson,
    required_params: &[String],
    params: &BTreeMap<String, LtrJson>,
) -> Result<LtrJson, String> {
    let missing: Vec<&str> = required_params
        .iter()
        .filter(|k| !params.contains_key(k.as_str()))
        .map(String::as_str)
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "Missing required param(s): [{}]",
            missing.join(",")
        ));
    }
    let mut budget = MAX_TEMPLATE_RENDER_BYTES;
    render_json_checked(template, params, &mut budget)
}

fn render_json_checked(
    val: &LtrJson,
    params: &BTreeMap<String, LtrJson>,
    budget: &mut usize,
) -> Result<LtrJson, String> {
    match val {
        LtrJson::String(s) => {
            let trimmed = s.trim();
            if let Some(inner) = trimmed
                .strip_prefix("{{")
                .and_then(|rest| rest.strip_suffix("}}"))
                && !inner.contains("{{")
                && !inner.contains("}}")
                && let Some(param_val) = params.get(inner.trim())
            {
                let cost = match param_val {
                    LtrJson::String(sv) => sv.len(),
                    other => other.to_json_string().len(),
                };
                *budget = budget
                    .checked_sub(cost)
                    .ok_or_else(|| "rendered LTR feature template exceeds size limit".to_owned())?;
                return Ok(param_val.clone());
            }
            let rendered = render_mustache(s, params);
            *budget = budget
                .checked_sub(rendered.len())
                .ok_or_else(|| "rendered LTR feature template exceeds size limit".to_owned())?;
            Ok(LtrJson::String(rendered))
        }
        LtrJson::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(render_json_checked(item, params, budget)?);
            }
            Ok(LtrJson::Array(out))
        }
        LtrJson::Object(map) => {
            let mut out = BTreeMap::new();
            for (k, v) in map {
                out.insert(k.clone(), render_json_checked(v, params, budget)?);
            }
            Ok(LtrJson::Object(out))
        }
        other => Ok(other.clone()),
    }
}

/// A named collection of [`FeatureDef`]s.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureSetDef {
    pub name: String,
    pub features: Vec<FeatureDef>,
    pub validation: Option<LtrJson>,
    pub version: u64,
}

impl FeatureSetDef {
    /// Parses a feature set definition from JSON.
    pub fn from_json(json: &LtrJson, fallback_name: Option<&str>) -> Result<Self, String> {
        let obj = json.get("featureset").unwrap_or(json);
        let name = obj
            .get_str("name")
            .or(fallback_name)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "featureset definition requires non-empty 'name'".to_owned())?
            .to_owned();
        let features = obj
            .get("features")
            .and_then(LtrJson::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|item| FeatureDef::from_json(item, None))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        if features.len() > MAX_FEATURES {
            return Err(format!(
                "featureset '{name}' exceeds maximum feature count ({MAX_FEATURES})"
            ));
        }
        let validation = json.get("validation").cloned();
        Ok(Self {
            name,
            features,
            validation,
            version: 1,
        })
    }

    /// Returns the ordered list of feature names in this set.
    #[must_use]
    pub fn feature_names(&self) -> Vec<String> {
        self.features.iter().map(|f| f.name.clone()).collect()
    }

    /// Serializes this feature set definition to JSON.
    #[must_use]
    pub fn to_json(&self) -> LtrJson {
        let mut obj = LtrJson::object();
        obj.insert("name", LtrJson::string(&self.name));
        obj.insert(
            "features",
            LtrJson::Array(self.features.iter().map(FeatureDef::to_json).collect()),
        );
        obj.insert("version", LtrJson::u64(self.version));
        obj
    }
}

/// Cached compiled representation of a feature set.
#[derive(Debug, Clone)]
pub struct CompiledFeatureSet {
    pub store: String,
    pub name: String,
    pub version: u64,
    pub feature_names: Vec<String>,
    pub feature_index: BTreeMap<String, usize>,
    pub features: Vec<FeatureDef>,
    pub estimated_bytes: usize,
}

impl CompiledFeatureSet {
    fn from_def(store: &str, def: &FeatureSetDef) -> Self {
        let mut feature_names = Vec::with_capacity(def.features.len());
        let mut feature_index = BTreeMap::new();
        let mut estimated_bytes = store.len() + def.name.len() + 64;
        for (i, f) in def.features.iter().enumerate() {
            estimated_bytes += f.name.len() + f.template.to_json_string().len() + 32;
            feature_names.push(f.name.clone());
            feature_index.insert(f.name.clone(), i);
        }
        Self {
            store: store.to_owned(),
            name: def.name.clone(),
            version: def.version,
            feature_names,
            feature_index,
            features: def.features.clone(),
            estimated_bytes,
        }
    }
}

/// Stored LTR model with compiled pure-Rust evaluator.
#[derive(Debug, Clone)]
pub struct StoredModel {
    pub name: String,
    pub model_type: ModelType,
    pub definition_raw: String,
    pub compiled: Arc<LtrModel>,
    pub feature_set_name: Option<String>,
    pub feature_names: Vec<String>,
    pub feature_normalizers: BTreeMap<String, FeatureNorm>,
}

impl StoredModel {
    /// Serializes model metadata and definition to JSON.
    #[must_use]
    pub fn to_json(&self) -> LtrJson {
        let mut model_obj = LtrJson::object();
        model_obj.insert("type", LtrJson::string(self.model_type.as_str()));
        model_obj.insert("definition", LtrJson::string(&self.definition_raw));
        if !self.feature_normalizers.is_empty() {
            let mut norms = LtrJson::object();
            for (fname, norm) in &self.feature_normalizers {
                norms.insert(fname, norm.to_json());
            }
            model_obj.insert("feature_normalizers", norms);
        }

        let mut obj = LtrJson::object();
        obj.insert("name", LtrJson::string(&self.name));
        obj.insert("model", model_obj);
        if let Some(fs) = &self.feature_set_name {
            obj.insert("featureset_name", LtrJson::string(fs));
        }
        obj.insert(
            "feature_names",
            LtrJson::Array(self.feature_names.iter().map(LtrJson::string).collect()),
        );
        obj
    }
}

/// Telemetry snapshot for the LTR compiled feature-set cache and stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LtrCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
    pub memory_bytes: usize,
    pub store_count: usize,
    pub feature_count: usize,
    pub featureset_count: usize,
    pub model_count: usize,
}

impl LtrCacheStats {
    /// Serializes cache stats in OpenSearch `/_ltr/_cachestats` shape.
    #[must_use]
    pub fn to_json(&self) -> LtrJson {
        let mut featureset = LtrJson::object();
        featureset.insert("evictions", LtrJson::u64(self.evictions));
        featureset.insert("hit_count", LtrJson::u64(self.hits));
        featureset.insert("miss_count", LtrJson::u64(self.misses));
        featureset.insert("entry_count", LtrJson::u64(self.entries as u64));
        featureset.insert("memory_in_bytes", LtrJson::u64(self.memory_bytes as u64));

        let mut caches = LtrJson::object();
        caches.insert("featureset", featureset);

        let mut obj = LtrJson::object();
        obj.insert("caches", caches);
        obj.insert("stores", LtrJson::u64(self.store_count as u64));
        obj.insert("features", LtrJson::u64(self.feature_count as u64));
        obj.insert("featuresets", LtrJson::u64(self.featureset_count as u64));
        obj.insert("models", LtrJson::u64(self.model_count as u64));
        obj
    }
}

#[derive(Debug, Clone, Default)]
struct FeatureStore {
    features: BTreeMap<String, FeatureDef>,
    featuresets: BTreeMap<String, FeatureSetDef>,
    models: BTreeMap<String, StoredModel>,
}

#[derive(Debug)]
struct LtrState {
    stores: BTreeMap<String, FeatureStore>,
    cache: BTreeMap<(String, String), Arc<CompiledFeatureSet>>,
    cache_order: VecDeque<(String, String)>,
    cache_capacity: usize,
    cache_hits: u64,
    cache_misses: u64,
    cache_evictions: u64,
}

impl Default for LtrState {
    fn default() -> Self {
        Self {
            stores: BTreeMap::new(),
            cache: BTreeMap::new(),
            cache_order: VecDeque::new(),
            cache_capacity: DEFAULT_CACHE_CAPACITY,
            cache_hits: 0,
            cache_misses: 0,
            cache_evictions: 0,
        }
    }
}

impl LtrState {
    fn invalidate_store_cache(&mut self, store: &str) {
        self.cache.retain(|(s, _), _| s != store);
        self.cache_order.retain(|(s, _)| s != store);
    }

    fn invalidate_featureset(&mut self, store: &str, name: &str) {
        let key = (store.to_owned(), name.to_owned());
        self.cache.remove(&key);
        self.cache_order.retain(|k| k != &key);
    }
}

/// Thread-safe in-memory Learning to Rank feature store engine with compiled feature-set cache.
#[derive(Debug)]
pub struct LtrEngine {
    state: RwLock<LtrState>,
}

impl Default for LtrEngine {
    fn default() -> Self {
        Self::new_in_memory()
    }
}

impl LtrEngine {
    /// Creates a new empty [`LtrEngine`] with default cache capacity.
    #[must_use]
    pub fn new_in_memory() -> Self {
        Self::with_cache_capacity(DEFAULT_CACHE_CAPACITY)
    }

    /// Creates a new [`LtrEngine`] with a custom compiled feature-set cache capacity.
    #[must_use]
    pub fn with_cache_capacity(capacity: usize) -> Self {
        Self {
            state: RwLock::new(LtrState {
                cache_capacity: capacity.max(1),
                ..LtrState::default()
            }),
        }
    }

    /// Creates a store (idempotent for OpenSearch semantics: returns `false` if already existed).
    pub fn create_store(&self, store: &str) -> bool {
        let mut st = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.stores.contains_key(store) {
            return false;
        }
        st.stores.insert(store.to_owned(), FeatureStore::default());
        true
    }

    /// Returns `true` if `store` exists.
    #[must_use]
    pub fn store_exists(&self, store: &str) -> bool {
        self.state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stores
            .contains_key(store)
    }

    /// Lists all store descriptors with resource counts.
    #[must_use]
    pub fn list_stores(&self) -> Vec<LtrJson> {
        let st = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.stores
            .iter()
            .map(|(name, fs)| {
                let mut entry = LtrJson::object();
                entry.insert("store", LtrJson::string(name));
                entry.insert("index", LtrJson::string(store_index_name(name)));
                entry.insert("version", LtrJson::u64(1));
                entry.insert("features", LtrJson::u64(fs.features.len() as u64));
                entry.insert("featuresets", LtrJson::u64(fs.featuresets.len() as u64));
                entry.insert("models", LtrJson::u64(fs.models.len() as u64));
                entry
            })
            .collect()
    }

    /// Returns store info JSON or `None` if missing.
    #[must_use]
    pub fn get_store(&self, store: &str) -> Option<LtrJson> {
        let st = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fs = st.stores.get(store)?;
        let mut entry = LtrJson::object();
        entry.insert("exists", LtrJson::Bool(true));
        entry.insert("store", LtrJson::string(store));
        entry.insert("index", LtrJson::string(store_index_name(store)));
        entry.insert("features", LtrJson::u64(fs.features.len() as u64));
        entry.insert("featuresets", LtrJson::u64(fs.featuresets.len() as u64));
        entry.insert("models", LtrJson::u64(fs.models.len() as u64));
        Some(entry)
    }

    /// Deletes a store and invalidates its cache entries.
    pub fn delete_store(&self, store: &str) -> Result<(), String> {
        let mut st = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.stores.remove(store).is_none() {
            return Err(format!("LTR store '{store}' not found"));
        }
        st.invalidate_store_cache(store);
        Ok(())
    }

    /// Inserts or replaces a feature in `store`.
    pub fn put_feature(&self, store: &str, feature: FeatureDef) -> Result<FeatureDef, String> {
        let mut st = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let s = st
            .stores
            .get_mut(store)
            .ok_or_else(|| format!("LTR store '{store}' not found"))?;
        s.features.insert(feature.name.clone(), feature.clone());
        Ok(feature)
    }

    /// Fetches a feature by name.
    #[must_use]
    pub fn get_feature(&self, store: &str, name: &str) -> Option<FeatureDef> {
        self.state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stores
            .get(store)?
            .features
            .get(name)
            .cloned()
    }

    /// Lists features in `store`, optionally filtering by substring `prefix`.
    #[must_use]
    pub fn list_features(&self, store: &str, prefix: Option<&str>) -> Vec<FeatureDef> {
        let st = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(s) = st.stores.get(store) else {
            return Vec::new();
        };
        s.features
            .values()
            .filter(|f| prefix.is_none_or(|p| p.is_empty() || f.name.contains(p)))
            .cloned()
            .collect()
    }

    /// Deletes a feature by name.
    pub fn delete_feature(&self, store: &str, name: &str) -> Result<FeatureDef, String> {
        let mut st = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let s = st
            .stores
            .get_mut(store)
            .ok_or_else(|| format!("LTR store '{store}' not found"))?;
        s.features
            .remove(name)
            .ok_or_else(|| format!("feature '{name}' not found in store '{store}'"))
    }

    /// Creates or updates a feature set in `store` and invalidates its cached compiled form.
    pub fn put_featureset(
        &self,
        store: &str,
        mut set: FeatureSetDef,
    ) -> Result<FeatureSetDef, String> {
        let mut st = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let s = st
            .stores
            .get_mut(store)
            .ok_or_else(|| format!("LTR store '{store}' not found"))?;
        if let Some(prev) = s.featuresets.get(&set.name) {
            set.version = prev.version + 1;
        }
        let name = set.name.clone();
        s.featuresets.insert(name.clone(), set.clone());
        st.invalidate_featureset(store, &name);
        Ok(set)
    }

    /// Fetches a feature set by name.
    #[must_use]
    pub fn get_featureset(&self, store: &str, name: &str) -> Option<FeatureSetDef> {
        self.state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stores
            .get(store)?
            .featuresets
            .get(name)
            .cloned()
    }

    /// Lists feature sets in `store`, optionally filtering by substring `prefix`.
    #[must_use]
    pub fn list_featuresets(&self, store: &str, prefix: Option<&str>) -> Vec<FeatureSetDef> {
        let st = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(s) = st.stores.get(store) else {
            return Vec::new();
        };
        s.featuresets
            .values()
            .filter(|fs| prefix.is_none_or(|p| p.is_empty() || fs.name.contains(p)))
            .cloned()
            .collect()
    }

    /// Appends features into an existing feature set (creating it if absent) and invalidates cache.
    pub fn add_features_to_set(
        &self,
        store: &str,
        set_name: &str,
        features: Vec<FeatureDef>,
    ) -> Result<FeatureSetDef, String> {
        let mut st = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let s = st
            .stores
            .get_mut(store)
            .ok_or_else(|| format!("LTR store '{store}' not found"))?;
        let entry = s
            .featuresets
            .entry(set_name.to_owned())
            .or_insert_with(|| FeatureSetDef {
                name: set_name.to_owned(),
                features: Vec::new(),
                validation: None,
                version: 0,
            });
        for feat in features {
            if let Some(existing) = entry.features.iter_mut().find(|f| f.name == feat.name) {
                *existing = feat;
            } else {
                entry.features.push(feat);
            }
        }
        entry.version += 1;
        let updated = entry.clone();
        st.invalidate_featureset(store, set_name);
        Ok(updated)
    }

    /// Appends all stored features matching `query` substring into `set_name`.
    pub fn add_features_by_query(
        &self,
        store: &str,
        set_name: &str,
        query: &str,
    ) -> Result<FeatureSetDef, String> {
        let matched = self.list_features(store, Some(query));
        self.add_features_to_set(store, set_name, matched)
    }

    /// Deletes a feature set and invalidates its cache entry.
    pub fn delete_featureset(&self, store: &str, name: &str) -> Result<FeatureSetDef, String> {
        let mut st = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let s = st
            .stores
            .get_mut(store)
            .ok_or_else(|| format!("LTR store '{store}' not found"))?;
        let removed = s
            .featuresets
            .remove(name)
            .ok_or_else(|| format!("featureset '{name}' not found in store '{store}'"))?;
        st.invalidate_featureset(store, name);
        Ok(removed)
    }

    /// Returns a compiled feature set from the cache, compiling and inserting on a miss.
    pub fn get_compiled_featureset(
        &self,
        store: &str,
        name: &str,
    ) -> Result<Arc<CompiledFeatureSet>, String> {
        let key = (store.to_owned(), name.to_owned());
        {
            let mut st = self
                .state
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(hit) = st.cache.get(&key).cloned() {
                st.cache_hits += 1;
                return Ok(hit);
            }
            st.cache_misses += 1;
            let def = st
                .stores
                .get(store)
                .ok_or_else(|| format!("LTR store '{store}' not found"))?
                .featuresets
                .get(name)
                .ok_or_else(|| format!("featureset '{name}' not found in store '{store}'"))?
                .clone();
            let compiled = Arc::new(CompiledFeatureSet::from_def(store, &def));
            if st.cache.len() >= st.cache_capacity
                && let Some(oldest) = st.cache_order.pop_front()
            {
                st.cache.remove(&oldest);
                st.cache_evictions += 1;
            }
            st.cache.insert(key.clone(), Arc::clone(&compiled));
            st.cache_order.push_back(key);
            Ok(compiled)
        }
    }

    /// Parses, compiles, and stores a model in `store`.
    pub fn put_model(
        &self,
        store: &str,
        name: &str,
        model_type: ModelType,
        definition_raw: &str,
        feature_set_name: Option<String>,
        explicit_feature_names: Option<Vec<String>>,
    ) -> Result<StoredModel, String> {
        self.put_model_with_normalizers(
            store,
            name,
            model_type,
            definition_raw,
            feature_set_name,
            explicit_feature_names,
            BTreeMap::new(),
        )
    }

    /// Parses, compiles, validates normalizers, and stores a model in `store`.
    #[allow(clippy::too_many_arguments)]
    pub fn put_model_with_normalizers(
        &self,
        store: &str,
        name: &str,
        model_type: ModelType,
        definition_raw: &str,
        feature_set_name: Option<String>,
        explicit_feature_names: Option<Vec<String>>,
        feature_normalizers: BTreeMap<String, FeatureNorm>,
    ) -> Result<StoredModel, String> {
        let mut st = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let s = st
            .stores
            .get_mut(store)
            .ok_or_else(|| format!("LTR store '{store}' not found"))?;
        let feature_names = if let Some(names) = explicit_feature_names {
            names
        } else if let Some(fs_name) = &feature_set_name {
            s.featuresets
                .get(fs_name)
                .ok_or_else(|| format!("featureset '{fs_name}' not found in store '{store}'"))?
                .feature_names()
        } else {
            Vec::new()
        };
        if !feature_names.is_empty() {
            for fname in feature_normalizers.keys() {
                if !feature_names.iter().any(|f| f == fname) {
                    return Err(format!("Feature {fname} not found in feature set"));
                }
            }
        }
        let compiled = Arc::new(LtrModel::parse(model_type, definition_raw, &feature_names)?);
        let stored = StoredModel {
            name: name.to_owned(),
            model_type,
            definition_raw: definition_raw.to_owned(),
            compiled,
            feature_set_name,
            feature_names,
            feature_normalizers,
        };
        s.models.insert(name.to_owned(), stored.clone());
        Ok(stored)
    }

    /// Fetches a stored model by name.
    #[must_use]
    pub fn get_model(&self, store: &str, name: &str) -> Option<StoredModel> {
        self.state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stores
            .get(store)?
            .models
            .get(name)
            .cloned()
    }

    /// Lists models in `store`, optionally filtering by substring `prefix`.
    #[must_use]
    pub fn list_models(&self, store: &str, prefix: Option<&str>) -> Vec<StoredModel> {
        let st = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(s) = st.stores.get(store) else {
            return Vec::new();
        };
        s.models
            .values()
            .filter(|m| prefix.is_none_or(|p| p.is_empty() || m.name.contains(p)))
            .cloned()
            .collect()
    }

    /// Deletes a model by name.
    pub fn delete_model(&self, store: &str, name: &str) -> Result<StoredModel, String> {
        let mut st = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let s = st
            .stores
            .get_mut(store)
            .ok_or_else(|| format!("LTR store '{store}' not found"))?;
        s.models
            .remove(name)
            .ok_or_else(|| format!("model '{name}' not found in store '{store}'"))
    }

    /// Clears the compiled feature-set cache globally or for a single store.
    pub fn clear_cache(&self, store: Option<&str>) -> usize {
        let mut st = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let before = st.cache.len();
        match store {
            Some(s) => st.invalidate_store_cache(s),
            None => {
                st.cache.clear();
                st.cache_order.clear();
            }
        }
        before.saturating_sub(st.cache.len())
    }

    /// Returns a snapshot of cache and store statistics.
    #[must_use]
    pub fn cache_stats(&self) -> LtrCacheStats {
        let st = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let memory_bytes: usize = st.cache.values().map(|c| c.estimated_bytes).sum();
        let mut feature_count = 0usize;
        let mut featureset_count = 0usize;
        let mut model_count = 0usize;
        for s in st.stores.values() {
            feature_count += s.features.len();
            featureset_count += s.featuresets.len();
            model_count += s.models.len();
        }
        LtrCacheStats {
            hits: st.cache_hits,
            misses: st.cache_misses,
            evictions: st.cache_evictions,
            entries: st.cache.len(),
            memory_bytes,
            store_count: st.stores.len(),
            feature_count,
            featureset_count,
            model_count,
        }
    }
}
