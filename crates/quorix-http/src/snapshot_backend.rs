//! Snapshot backend over the live indices of a [`SingleNodeEngine`]: captures mappings,
//! settings, aliases and documents for `_snapshot` and recreates indices for `_restore`.

use std::sync::Arc;

use quorix_common::IndexSettingsUpdate;
use quorix_plugins::{
    RestoredIndexData, SnapshotClusterBackend, SnapshotIndexInput, SnapshotSegmentInput,
};
use serde_json::{Map, Value};

use crate::engine::SingleNodeEngine;
use crate::indices_ops::{is_index_closed, snapshot_create_body};

/// Blob that holds the documents of an index; an unchanged index shares it between snapshots.
const DOCUMENTS_BLOB: &str = "_documents.json";

/// [`SnapshotClusterBackend`] reading from and restoring into one engine.
pub struct EngineSnapshotBackend {
    engine: Arc<SingleNodeEngine>,
}

impl EngineSnapshotBackend {
    /// Creates a backend for `engine`.
    #[must_use]
    pub fn new(engine: Arc<SingleNodeEngine>) -> Self {
        Self { engine }
    }

    /// The names a create request selects; an empty list or `_all` selects every visible index.
    fn select(&self, patterns: &[String]) -> Vec<String> {
        let mut all: Vec<String> = self
            .engine
            .list_indices()
            .into_iter()
            .map(|i| i.name)
            .collect();
        all.sort();
        let wants_all = patterns.is_empty()
            || patterns
                .iter()
                .all(|p| p.trim().is_empty() || p.trim() == "_all" || p.trim() == "*");
        if wants_all {
            all.retain(|n| !n.starts_with('.'));
            return all;
        }
        let expr = patterns.join(",");
        let mut names = self
            .engine
            .resolve_indices(Some(&expr), true, true)
            .unwrap_or_default();
        names.sort();
        names.dedup();
        names
    }

    fn capture_one(&self, name: &str) -> Option<SnapshotIndexInput> {
        let meta = self.engine.get_index_metadata(name).ok()?;
        let (body, blocks) = snapshot_create_body(&meta).ok()?;
        let Value::Object(def) = serde_json::from_slice::<Value>(&body).ok()? else {
            return None;
        };
        let mappings = def
            .get("mappings")
            .cloned()
            .unwrap_or(Value::Object(Map::new()));
        let mut stored = Map::new();
        stored.insert(
            "settings".to_owned(),
            def.get("settings")
                .cloned()
                .unwrap_or(Value::Object(Map::new())),
        );
        let blocks: Map<String, Value> = blocks
            .into_iter()
            .map(|(key, value)| (key, Value::String(value)))
            .collect();
        stored.insert("blocks".to_owned(), Value::Object(blocks));
        let state = self.engine.store.current_state();
        let mut aliases = Map::new();
        for (alias, d) in state.aliases_for_index(name) {
            let mut o = Map::new();
            if let Some(f) = d.filter.as_deref()
                && let Ok(v) = serde_json::from_str::<Value>(f)
            {
                o.insert("filter".to_owned(), v);
            }
            if let Some(r) = d.index_routing {
                o.insert("index_routing".to_owned(), Value::String(r));
            }
            if let Some(r) = d.search_routing {
                o.insert("search_routing".to_owned(), Value::String(r));
            }
            if let Some(w) = d.is_write_index {
                o.insert("is_write_index".to_owned(), Value::Bool(w));
            }
            if let Some(h) = d.is_hidden {
                o.insert("is_hidden".to_owned(), Value::Bool(h));
            }
            aliases.insert(alias, Value::Object(o));
        }
        stored.insert("aliases".to_owned(), Value::Object(aliases));
        let docs = self.engine.collect_index_docs(name).ok()?;
        let mut items = Vec::with_capacity(docs.len());
        for (id, src, routing) in docs {
            let source = serde_json::from_slice::<Value>(&src).ok()?;
            let mut o = Map::new();
            o.insert("_id".to_owned(), Value::String(id));
            if let Some(routing) = routing {
                o.insert("_routing".to_owned(), Value::String(routing));
            }
            o.insert("_source".to_owned(), source);
            items.push(Value::Object(o));
        }
        Some(SnapshotIndexInput {
            name: name.to_owned(),
            mappings_json: mappings.to_string(),
            settings_json: Value::Object(stored).to_string(),
            documents_json: String::new(),
            segments: vec![SnapshotSegmentInput {
                name: DOCUMENTS_BLOB.to_owned(),
                bytes: Value::Array(items).to_string().into_bytes(),
            }],
            vectors: Vec::new(),
        })
    }
}

impl SnapshotClusterBackend for EngineSnapshotBackend {
    fn check_restore_target(&self, name: &str) -> Result<(), String> {
        if self.engine.exists_index(name) {
            let closed = self
                .engine
                .get_index_metadata(name)
                .is_ok_and(|m| is_index_closed(&m));
            if !closed {
                return Err(open_index_message(name));
            }
        }
        Ok(())
    }

    fn capture_indices(&self, patterns: &[String]) -> Vec<SnapshotIndexInput> {
        self.select(patterns)
            .iter()
            .filter_map(|n| self.capture_one(n))
            .collect()
    }

    fn restore_index(&self, data: RestoredIndexData) -> Result<(), String> {
        let name = &data.target_name;
        // Older snapshots hold the documents in the manifest.
        let documents = data
            .segments
            .iter()
            .find(|s| s.name == DOCUMENTS_BLOB)
            .map_or(data.documents_json.as_bytes(), |s| s.bytes.as_slice());
        let items = serde_json::from_slice::<Vec<Value>>(documents)
            .map_err(|e| format!("documents of index [{name}] in the snapshot are damaged: {e}"))?;
        if self.engine.exists_index(name) {
            let closed = self
                .engine
                .get_index_metadata(name)
                .is_ok_and(|m| is_index_closed(&m));
            if !closed {
                return Err(open_index_message(name));
            }
            self.engine.delete_index(name).map_err(|e| e.to_string())?;
        }
        let stored: Value =
            serde_json::from_str(&data.settings_json).unwrap_or_else(|_| Value::Object(Map::new()));
        let mut create = Map::new();
        if let Some(s) = stored.get("settings") {
            create.insert("settings".to_owned(), s.clone());
        }
        if let Some(a) = stored
            .get("aliases")
            .filter(|a| a.as_object().is_some_and(|o| !o.is_empty()))
        {
            create.insert("aliases".to_owned(), a.clone());
        }
        if let Ok(m) = serde_json::from_str::<Value>(&data.mappings_json) {
            create.insert("mappings".to_owned(), m);
        }
        let body = Value::Object(create).to_string();
        self.engine
            .create_index(name, body.as_bytes())
            .map_err(|e| e.to_string())?;
        let mut docs = Vec::with_capacity(items.len());
        for item in items {
            let Some(id) = item.get("_id").and_then(Value::as_str) else {
                continue;
            };
            let src = item.get("_source").cloned().unwrap_or(Value::Null);
            let routing = item
                .get("_routing")
                .and_then(Value::as_str)
                .map(str::to_owned);
            docs.push((id.to_owned(), src.to_string().into_bytes(), routing));
        }
        self.engine
            .write_index_docs(name, docs)
            .map_err(|e| e.to_string())?;
        let blocks = stored.get("blocks").and_then(Value::as_object);
        if let Some(blocks) = blocks.filter(|blocks| !blocks.is_empty()) {
            let mut update = IndexSettingsUpdate::default();
            for (key, value) in blocks {
                update = update.set_extra(key.clone(), value.as_str().unwrap_or("true").to_owned());
            }
            self.engine
                .update_settings(name, update)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

fn open_index_message(name: &str) -> String {
    format!(
        "cannot restore index [{name}] because an open index with same name already exists in the cluster. Either close or delete the existing index or restore the index under a different name by providing a rename pattern and replacement name"
    )
}
