//! Durable form of the learning-to-rank stores: features, feature sets and models.

use super::{FeatureDef, FeatureSetDef, FeatureStore, LtrEngine, StoredModel};
use crate::ltr::json::{LtrJson, parse_json};
use crate::ltr::models::{LtrModel, ModelType, parse_feature_normalizers};
use std::collections::BTreeMap;
use std::sync::Arc;

fn featureset_json(set: &FeatureSetDef) -> LtrJson {
    let mut obj = set.to_json();
    if let Some(validation) = &set.validation {
        obj.insert("validation", validation.clone());
    }
    obj
}

fn featureset_from_json(value: &LtrJson) -> Result<FeatureSetDef, String> {
    let mut set = FeatureSetDef::from_json(value, None)?;
    set.version = value.get("version").and_then(LtrJson::as_u64).unwrap_or(1);
    Ok(set)
}

fn model_json(model: &StoredModel) -> LtrJson {
    let mut obj = LtrJson::object();
    obj.insert("name", LtrJson::string(&model.name));
    obj.insert("type", LtrJson::string(model.model_type.as_str()));
    obj.insert("definition", LtrJson::string(&model.definition_raw));
    if let Some(name) = &model.feature_set_name {
        obj.insert("featureset_name", LtrJson::string(name));
    }
    obj.insert(
        "feature_names",
        LtrJson::Array(model.feature_names.iter().map(LtrJson::string).collect()),
    );
    if !model.feature_normalizers.is_empty() {
        let mut norms = LtrJson::object();
        for (fname, norm) in &model.feature_normalizers {
            norms.insert(fname, norm.to_json());
        }
        obj.insert("feature_normalizers", norms);
    }
    obj
}

fn model_from_json(value: &LtrJson) -> Result<StoredModel, String> {
    let name = value
        .get_str("name")
        .ok_or("model without [name]")?
        .to_owned();
    let model_type = ModelType::parse(value.get_str("type").ok_or("model without [type]")?)?;
    let definition_raw = value
        .get_str("definition")
        .ok_or("model without [definition]")?
        .to_owned();
    let feature_names: Vec<String> = value
        .get("feature_names")
        .and_then(LtrJson::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(LtrJson::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let feature_normalizers = match value.get("feature_normalizers") {
        Some(v) => parse_feature_normalizers(v)?,
        None => BTreeMap::new(),
    };
    let compiled = Arc::new(LtrModel::parse(
        model_type,
        &definition_raw,
        &feature_names,
    )?);
    Ok(StoredModel {
        name,
        model_type,
        definition_raw,
        compiled,
        feature_set_name: value.get_str("featureset_name").map(str::to_owned),
        feature_names,
        feature_normalizers,
    })
}

impl LtrEngine {
    /// Serializes every store with its features, feature sets and models as JSON text for
    /// durable storage. The compiled cache is not part of it.
    #[must_use]
    pub fn export_state(&self) -> String {
        let st = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stores = Vec::with_capacity(st.stores.len());
        for (name, store) in &st.stores {
            let mut entry = LtrJson::object();
            entry.insert("name", LtrJson::string(name));
            entry.insert(
                "features",
                LtrJson::Array(store.features.values().map(FeatureDef::to_json).collect()),
            );
            entry.insert(
                "featuresets",
                LtrJson::Array(store.featuresets.values().map(featureset_json).collect()),
            );
            entry.insert(
                "models",
                LtrJson::Array(store.models.values().map(model_json).collect()),
            );
            stores.push(entry);
        }
        let mut root = LtrJson::object();
        root.insert("stores", LtrJson::Array(stores));
        root.to_json_string()
    }

    /// Replaces all stores with state produced by [`Self::export_state`] and drops the compiled
    /// cache. Nothing is changed when the input is invalid.
    ///
    /// # Errors
    ///
    /// Returns a description of the first invalid entry.
    pub fn import_state(&self, raw: &str) -> Result<(), String> {
        let root = parse_json(raw)?;
        let mut stores = BTreeMap::new();
        for entry in root
            .get("stores")
            .and_then(LtrJson::as_array)
            .ok_or("missing [stores]")?
        {
            let name = entry
                .get_str("name")
                .ok_or("store without [name]")?
                .to_owned();
            let items = |key: &str| -> Result<&[LtrJson], String> {
                entry
                    .get(key)
                    .and_then(LtrJson::as_array)
                    .ok_or_else(|| format!("store [{name}] without [{key}]"))
            };
            let mut store = FeatureStore::default();
            for item in items("features")? {
                let feature = FeatureDef::from_json(item, None)?;
                store.features.insert(feature.name.clone(), feature);
            }
            for item in items("featuresets")? {
                let set = featureset_from_json(item)?;
                store.featuresets.insert(set.name.clone(), set);
            }
            for item in items("models")? {
                let model = model_from_json(item)?;
                store.models.insert(model.name.clone(), model);
            }
            stores.insert(name, store);
        }
        let mut st = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.stores = stores;
        st.cache.clear();
        st.cache_order.clear();
        Ok(())
    }
}
