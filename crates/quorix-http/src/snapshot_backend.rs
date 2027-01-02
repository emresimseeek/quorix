//! Snapshot backend over the live indices of a [`SingleNodeEngine`]: reads the committed files
//! of an index through the same pin that serves a recovery, and builds a restored index from
//! files through the same target that receives one.
//!
//! In a cluster the copy of an index is taken on a node that holds a good copy, and the files of
//! a restored index are written on the node that is its primary; both go through a call to that
//! node (see [`crate::snapshot_node`]), which reads or writes the repository itself.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use hyper::body::Bytes;
use quorix_common::{
    BoxFuture, IndexSettingsUpdate, IndexUuid, NodeId, PRIMARY_TERM_PLACEMENT_VERSION, QuorixError,
    SHARD_PLACEMENT_VERSION, ShardKey,
};
use quorix_plugins::{
    RestoreNote, RestoreSink, RestoredIndexData, ShardFile, SnapshotClusterBackend,
    SnapshotDataStream, SnapshotError, SnapshotFileRef, SnapshotIndexMeta, SnapshotRepository,
    SnapshotShardSource, UploadedIndex, restore_files, upload_shard,
};
use serde_json::{Map, Value, json};

use crate::cluster_service::NodeHttpRequest;
use crate::engine::{RestoredStream, SingleNodeEngine};
use crate::indices_ops::{is_index_closed, snapshot_create_body};
use crate::recovery::{RecoveryFile, RecoverySource, RecoveryTarget};

/// Longest a call to another node for one index may take.
const NODE_CALL_TIMEOUT: Duration = Duration::from_secs(3600);
/// How long a restore waits for the node of the primary to open the new index.
const PRIMARY_WAIT: Duration = Duration::from_secs(60);
const PRIMARY_POLL: Duration = Duration::from_millis(100);

/// [`SnapshotClusterBackend`] reading from and restoring into one engine (and, in a cluster,
/// through the other nodes of it).
pub struct EngineSnapshotBackend {
    engine: Arc<SingleNodeEngine>,
    /// Headers of the request that calls to other nodes repeat (the credentials).
    headers: Vec<(String, String)>,
    /// Backing indices this restore created, with their data stream: a failed restore removes
    /// the stream as a whole.
    created_streams: std::sync::Mutex<std::collections::BTreeMap<String, String>>,
}

/// The pinned commit of a local index copy.
struct LocalSource {
    source: RecoverySource,
    files: Vec<ShardFile>,
}

impl LocalSource {
    fn new(source: RecoverySource) -> Self {
        let files = source
            .files
            .iter()
            .map(|f| ShardFile {
                name: f.name.clone(),
                len: f.len,
                xxh3: f.xxh3,
            })
            .collect();
        Self { source, files }
    }
}

impl SnapshotShardSource for LocalSource {
    fn commit(&self) -> &[u8] {
        &self.source.commit
    }

    fn files(&self) -> &[ShardFile] {
        &self.files
    }

    fn read(&self, name: &str, offset: u64, len: usize) -> Result<Vec<u8>, String> {
        self.source
            .read(name, offset, len)
            .map(|b| b.to_vec())
            .map_err(|e| e.to_string())
    }
}

/// Deletes the index that a restore created, unless the restore finished.
struct DiscardOnDrop<'a> {
    engine: &'a Arc<SingleNodeEngine>,
    name: String,
    /// The data stream this restore created with the index.
    stream: Option<String>,
    armed: bool,
}

impl Drop for DiscardOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            discard_index(self.engine, &self.name, self.stream.as_deref());
        }
    }
}

/// Removes an index that a restore created: with its data stream when it made one. A block that
/// refuses the delete is lifted first.
fn discard_index(engine: &SingleNodeEngine, name: &str, stream: Option<&str>) {
    if let Some(stream) = stream {
        if engine
            .get_data_streams(Some(stream))
            .iter()
            .any(|d| d.name == stream)
        {
            let _ = engine.delete_data_stream(stream);
        }
        return;
    }
    if !engine.exists_index(name) {
        return;
    }
    if engine.delete_index(name).is_err() {
        let mut update = IndexSettingsUpdate::default();
        for block in [
            "index.blocks.read",
            "index.blocks.write",
            "index.blocks.read_only",
            "index.blocks.metadata",
            "index.blocks.read_only_allow_delete",
        ] {
            update = update.remove_extra(block);
        }
        let _ = engine.update_settings(name, update);
        let _ = engine.delete_index(name);
    }
}

/// The files of a restored index go into a recovery target.
struct TargetSink {
    target: RecoveryTarget,
}

impl RestoreSink for TargetSink {
    fn write(&mut self, name: &str, offset: u64, data: &[u8]) -> Result<(), String> {
        self.target
            .write(name, offset, data)
            .map_err(|e| e.to_string())
    }

    fn finish(&mut self, commit: &[u8], files: &[ShardFile]) -> Result<(), String> {
        let files: Vec<RecoveryFile> = files
            .iter()
            .map(|f| RecoveryFile {
                name: f.name.clone(),
                len: f.len,
                xxh3: f.xxh3,
            })
            .collect();
        self.target
            .finish_restored(commit, &files)
            .map_err(|e| e.to_string())
    }
}

fn store_error(err: &QuorixError) -> SnapshotError {
    SnapshotError::Store(err.to_string())
}

/// Pins the committed state of the local copy of `uuid` and copies its files into `repo`.
#[allow(dead_code)]
pub(crate) async fn copy_local_index(
    engine: &Arc<SingleNodeEngine>,
    repo: &SnapshotRepository,
    uuid: &quorix_common::IndexUuid,
    name: &str,
) -> Result<UploadedIndex, SnapshotError> {
    copy_local_unit(engine, repo, ShardKey::whole(*uuid), name).await
}

fn active_snapshots() -> &'static Mutex<HashMap<IndexUuid, usize>> {
    static ACTIVE: OnceLock<Mutex<HashMap<IndexUuid, usize>>> = OnceLock::new();
    ACTIVE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns `true` while a local snapshot copy for `uuid` is running on this node.
#[must_use]
pub fn has_active_snapshot(uuid: IndexUuid) -> bool {
    active_snapshots()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&uuid)
}

struct SnapshotGuard(IndexUuid);

impl SnapshotGuard {
    fn enter(uuid: IndexUuid) -> Self {
        let mut map = active_snapshots()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *map.entry(uuid).or_insert(0) += 1;
        Self(uuid)
    }
}

impl Drop for SnapshotGuard {
    fn drop(&mut self) {
        let mut map = active_snapshots()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(count) = map.get_mut(&self.0) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                map.remove(&self.0);
            }
        }
    }
}

fn check_snapshot_layout(
    engine: &SingleNodeEngine,
    uuid: IndexUuid,
    index: &SnapshotIndexMeta,
) -> Result<(), SnapshotError> {
    let state = engine.store.current_state();
    let Some(meta) = state.index_by_uuid(&uuid) else {
        return Err(SnapshotError::Store(format!(
            "index [{}] disappeared during snapshot",
            index.name
        )));
    };
    let converting = meta
        .unit_allocations()
        .any(|(_, alloc)| alloc.is_converting());
    let expected_units = u32::try_from(index.shard_count).unwrap_or(u32::MAX);
    if converting
        || meta.is_split() != index.split
        || (index.split && meta.unit_count() != expected_units)
    {
        return Err(SnapshotError::Store(format!(
            "index [{}] changed shard layout during snapshot",
            index.name
        )));
    }
    Ok(())
}

/// Pins the committed state of local shard unit `key` and copies its files into `repo`.
pub(crate) async fn copy_local_unit(
    engine: &Arc<SingleNodeEngine>,
    repo: &SnapshotRepository,
    key: ShardKey,
    name: &str,
) -> Result<UploadedIndex, SnapshotError> {
    let _snapshot_guard = SnapshotGuard::enter(key.uuid);
    let source = match engine.open_recovery_source_of(key) {
        Ok(source) => source,
        Err(QuorixError::NoLocalCopy { .. }) => {
            return Err(SnapshotError::NoPrimary(name.to_owned()));
        }
        Err(err) => return Err(store_error(&err)),
    };
    let source = LocalSource::new(source);
    upload_shard(repo, &source).await
}

/// Writes the files of a snapshot into the (new, empty) local copy of the index `name`.
#[allow(dead_code)]
pub(crate) async fn restore_local_index(
    engine: &Arc<SingleNodeEngine>,
    repo: &SnapshotRepository,
    name: &str,
    commit: &[u8],
    files: &[SnapshotFileRef],
) -> Result<(), SnapshotError> {
    restore_local_unit(engine, repo, name, 0, commit, files).await
}

/// Writes the files of a snapshot into the (new, empty) local copy of shard `unit` of `name`.
pub(crate) async fn restore_local_unit(
    engine: &Arc<SingleNodeEngine>,
    repo: &SnapshotRepository,
    name: &str,
    unit: u32,
    commit: &[u8],
    files: &[SnapshotFileRef],
) -> Result<(), SnapshotError> {
    let meta = engine
        .get_index_metadata(name)
        .map_err(|e| store_error(&e))?;
    let target = engine
        .recovery_target_of(&meta, unit)
        .map_err(|e| store_error(&e))?;
    let mut sink = TargetSink { target };
    restore_files(repo, commit, files, &mut sink).await?;
    // A standalone node has no promoter, so align the shard term with the allocated state term.
    if !engine.cluster().is_clustered() {
        let state_term = meta
            .unit_allocation(unit)
            .unwrap_or(&meta.allocation)
            .primary_term;
        if state_term > 1 {
            engine
                .set_primary_term_of(ShardKey::new(meta.uuid, unit), state_term)
                .map_err(|e| store_error(&e))?;
        }
    }
    Ok(())
}

struct UnitRestore<'a> {
    name: &'a str,
    uuid: quorix_common::IndexUuid,
    unit: u32,
    commit: &'a [u8],
    files: &'a [SnapshotFileRef],
}

impl EngineSnapshotBackend {
    /// Creates a backend for `engine`. `headers` are repeated in calls to other nodes.
    #[must_use]
    pub fn new(engine: Arc<SingleNodeEngine>, headers: Vec<(String, String)>) -> Self {
        Self {
            engine,
            headers,
            created_streams: std::sync::Mutex::new(std::collections::BTreeMap::new()),
        }
    }

    /// Creates a backend for a background job: calls to other nodes act as the node itself.
    #[must_use]
    pub fn for_job(engine: Arc<SingleNodeEngine>) -> Self {
        let marker = (
            crate::cluster_service::NODE_IDENTITY_HEADER.to_owned(),
            "1".to_owned(),
        );
        Self::new(engine, vec![marker])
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
            let backing: std::collections::BTreeSet<String> = self
                .engine
                .get_data_streams(None)
                .iter()
                .flat_map(|d| d.backing_indices.clone())
                .collect();
            all.retain(|n| !n.starts_with('.') || backing.contains(n));
            return all;
        }
        let expr = patterns.join(",");
        let mut names = self
            .engine
            .resolve_indices(Some(&expr), true, true)
            .unwrap_or_default();
        // A data stream that is named brings its backing indices along.
        for p in patterns {
            let p = p.trim();
            if !p.is_empty() && !p.starts_with('-') {
                for ds in self.engine.get_data_streams(Some(p)) {
                    names.extend(ds.backing_indices.iter().cloned());
                }
            }
        }
        names.sort();
        names.dedup();
        names
    }

    /// What a snapshot records of an index besides its files.
    fn index_meta(&self, name: &str) -> Option<SnapshotIndexMeta> {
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
        if let Some(ver) = def.get(quorix_analysis::ANALYSIS_VERSION_KEY) {
            stored.insert(
                quorix_analysis::ANALYSIS_VERSION_KEY.to_owned(),
                ver.clone(),
            );
        }
        let blocks: Map<String, Value> = blocks
            .into_iter()
            .map(|(key, value)| (key, Value::String(value)))
            .collect();
        stored.insert("blocks".to_owned(), Value::Object(blocks));
        stored.insert("closed".to_owned(), Value::Bool(is_index_closed(&meta)));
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
        let unit_count = self.engine.unit_count_for(&meta);
        let split = meta.is_split() || unit_count > 1;
        let shard_count = if split {
            usize::try_from(unit_count).unwrap_or(1).max(1)
        } else {
            usize::try_from(meta.settings.number_of_shards)
                .unwrap_or(1)
                .max(1)
        };
        Some(SnapshotIndexMeta {
            name: name.to_owned(),
            uuid: meta.uuid.to_string(),
            mappings_json: mappings.to_string(),
            settings_json: Value::Object(stored).to_string(),
            shard_count,
            split,
        })
    }

    /// The nodes that can copy `unit` of `name`, best first: this node when it holds a copy that
    /// is in sync, then the primary, then the other copies that are in sync.
    fn copy_nodes(&self, name: &str, unit: u32) -> Vec<NodeId> {
        let cluster = self.engine.cluster();
        let local = cluster.local_node_id();
        if !cluster.is_clustered() {
            return vec![local];
        }
        let state = self.engine.store.current_state();
        let Some(meta) = state.index_by_name(name) else {
            return Vec::new();
        };
        let alloc = if meta.is_split() {
            let Some(alloc) = meta.unit_allocation(unit) else {
                return Vec::new();
            };
            alloc
        } else {
            &meta.allocation
        };
        let mut nodes: Vec<NodeId> = Vec::new();
        let holds = alloc.primary.as_ref() == Some(&local) || alloc.in_sync.contains(&local);
        let unplaced = alloc.primary.is_none() && alloc.in_sync.is_empty();
        if holds || unplaced {
            nodes.push(local.clone());
        }
        for node in alloc.primary.iter().chain(&alloc.in_sync) {
            if !nodes.contains(node) {
                nodes.push(node.clone());
            }
        }
        nodes
    }

    fn call(&self, method: &str, path: String, body: Vec<u8>) -> NodeHttpRequest {
        let mut headers = self.headers.clone();
        headers.push(("content-type".to_owned(), "application/json".to_owned()));
        NodeHttpRequest {
            method: method.to_owned(),
            path,
            headers,
            body: Bytes::from(body),
            timeout: NODE_CALL_TIMEOUT,
            node_identity: NodeHttpRequest::identity_of(&self.headers),
        }
    }

    async fn copy_unit(
        &self,
        repo: &SnapshotRepository,
        index: &SnapshotIndexMeta,
        unit: u32,
    ) -> Result<UploadedIndex, SnapshotError> {
        let local = self.engine.cluster().local_node_id();
        let uuid: quorix_common::IndexUuid = index
            .uuid
            .parse()
            .map_err(|e: QuorixError| store_error(&e))?;
        let key = ShardKey::new(uuid, unit);
        check_snapshot_layout(&self.engine, uuid, index)?;
        let mut last: Option<SnapshotError> = None;
        for node in self.copy_nodes(&index.name, unit) {
            let attempt = if node == local {
                copy_local_unit(&self.engine, repo, key, &index.name).await
            } else {
                let shard_q = if unit == 0 {
                    String::new()
                } else {
                    format!("&shard={unit}")
                };
                let request = self.call(
                    "PUT",
                    format!(
                        "/_snapshot/{}/_shard_copy?quorix_node_copy={}{shard_q}",
                        crate::snapshot_node::encode_path(&repo.name),
                        index.uuid
                    ),
                    Vec::new(),
                );
                match self.engine.cluster().node_http(&node, request).await {
                    Ok(reply) if reply.status == 200 => {
                        serde_json::from_slice::<Value>(&reply.body)
                            .map_err(|e| SnapshotError::Store(e.to_string()))
                            .and_then(|v| UploadedIndex::from_value(&v))
                    }
                    Ok(reply) => Err(SnapshotError::Store(error_reason(
                        &reply.body,
                        node.as_ref(),
                    ))),
                    Err(err) => Err(SnapshotError::Store(format!(
                        "node [{node}] cannot copy [{}] shard [{unit}]: {err}",
                        index.name
                    ))),
                }
            };
            match attempt {
                Ok(up) => {
                    // Fail this index if a layout conversion started or committed mid-copy so a
                    // snapshot never mixes whole and split units.
                    check_snapshot_layout(&self.engine, uuid, index)?;
                    return Ok(up);
                }
                Err(err) => last = Some(err),
            }
        }
        Err(last.unwrap_or_else(|| SnapshotError::NoPrimary(index.name.clone())))
    }

    /// Waits until the cluster state names the node of the primary of `unit` of `name`.
    async fn primary_of(&self, name: &str, unit: u32) -> Result<NodeId, SnapshotError> {
        let mut waited = Duration::ZERO;
        loop {
            let primary = self
                .engine
                .store
                .current_state()
                .index_by_name(name)
                .and_then(|m| {
                    if m.is_split() {
                        m.unit_allocation(unit).and_then(|a| a.primary.clone())
                    } else {
                        m.allocation.primary.clone()
                    }
                });
            if let Some(node) = primary {
                return Ok(node);
            }
            if waited >= PRIMARY_WAIT {
                return Err(SnapshotError::Store(format!(
                    "no node was assigned the primary of [{name}] shard [{unit}]"
                )));
            }
            tokio::time::sleep(PRIMARY_POLL).await;
            waited += PRIMARY_POLL;
        }
    }

    async fn restore_one_unit(
        &self,
        repo: &SnapshotRepository,
        target: UnitRestore<'_>,
        clustered: bool,
    ) -> Result<(), SnapshotError> {
        let UnitRestore {
            name,
            uuid,
            unit,
            commit,
            files,
        } = target;
        let local = self.engine.cluster().local_node_id();
        let primary = if clustered {
            self.primary_of(name, unit).await?
        } else {
            local.clone()
        };
        if primary == local {
            restore_local_unit(&self.engine, repo, name, unit, commit, files).await
        } else {
            let files: Vec<Value> = files.iter().map(SnapshotFileRef::to_value).collect();
            let body = json!({
                "index": name,
                "shard": unit,
                "commit": quorix_plugins::snapshot::data::to_hex(commit),
                "files": files,
            });
            let shard_q = if unit == 0 {
                String::new()
            } else {
                format!("&shard={unit}")
            };
            let request = self.call(
                "POST",
                format!(
                    "/_snapshot/{}/_shard_restore?quorix_node_restore={uuid}{shard_q}",
                    crate::snapshot_node::encode_path(&repo.name)
                ),
                body.to_string().into_bytes(),
            );
            let reply = self
                .engine
                .cluster()
                .node_http(&primary, request)
                .await
                .map_err(|e| {
                    SnapshotError::Store(format!(
                        "node [{primary}] cannot restore [{name}] shard [{unit}]: {e}"
                    ))
                })?;
            if reply.status != 200 {
                return Err(SnapshotError::Store(error_reason(
                    &reply.body,
                    primary.as_ref(),
                )));
            }
            Ok(())
        }
    }

    async fn restore_inner(
        &self,
        repo: &SnapshotRepository,
        data: &RestoredIndexData,
    ) -> Result<(), SnapshotError> {
        let name = &data.target_name;
        let began = now_millis();
        let stream = data.data_stream.as_ref();
        let unit_count = if data.is_split {
            data.shard_count.max(1)
        } else {
            1
        };
        let mut primary_terms: Vec<u64> = (0..unit_count)
            .map(|u| data.primary_terms.get(u).copied().unwrap_or(1).max(1))
            .collect();
        let closed_existing = if self.engine.exists_index(name) {
            let meta = self
                .engine
                .get_index_metadata(name)
                .map_err(|e| store_error(&e))?;
            if !is_index_closed(&meta) || stream.is_some() {
                return Err(SnapshotError::Store(open_index_message(name)));
            }
            for (unit, slot) in primary_terms.iter_mut().enumerate() {
                let u = u32::try_from(unit).unwrap_or(0);
                let closed_term = meta
                    .unit_allocation(u)
                    .unwrap_or(&meta.allocation)
                    .primary_term;
                *slot = (*slot).max(closed_term);
            }
            true
        } else {
            false
        };
        if primary_terms.iter().all(|&t| t <= 1) {
            primary_terms.clear();
        }
        let stored: Value =
            serde_json::from_str(&data.settings_json).unwrap_or_else(|_| Value::Object(Map::new()));
        let clustered = self.engine.cluster().is_clustered();
        if clustered {
            let version = self.engine.store.current_state().placement_version;
            if !primary_terms.is_empty() && version < PRIMARY_TERM_PLACEMENT_VERSION {
                let max_term = primary_terms.iter().copied().max().unwrap_or(1);
                return Err(SnapshotError::Store(format!(
                    "cannot restore index [{name}] because its primary term [{max_term}] requires all cluster nodes to be upgraded first; upgrade all nodes to 1.0.7 or newer, then restore the index again"
                )));
            }
            if data.is_split && version < SHARD_PLACEMENT_VERSION {
                return Err(SnapshotError::Store(format!(
                    "cannot restore split index [{name}] into a cluster running placement version [{version}]; requires version [{SHARD_PLACEMENT_VERSION}]"
                )));
            }
        }
        if closed_existing {
            self.engine
                .delete_index(name)
                .map_err(|e| store_error(&e))?;
        }
        let mut settings = stored
            .get("settings")
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        // In a cluster the replicas are added once the files are in place: they then recover
        // from the restored primary the normal way.
        let wanted_replicas = settings
            .get("index.number_of_replicas")
            .and_then(|v| match v {
                Value::String(s) => s.parse::<u32>().ok(),
                other => other.as_u64().and_then(|n| u32::try_from(n).ok()),
            })
            .unwrap_or(0);
        if let Some(obj) = settings.as_object_mut() {
            if clustered && wanted_replicas > 0 {
                obj.insert("index.number_of_replicas".to_owned(), json!(0));
            }
            // Until the files are in, a stop in the middle (a killed node) must not leave an
            // index that looks empty but healthy: reads are refused.
            obj.insert("index.blocks.read".to_owned(), json!("true"));
        }
        let mut create = Map::new();
        create.insert("settings".to_owned(), settings);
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
        let restored_stream = stream.map(|ds| RestoredStream {
            name: &ds.name,
            timestamp_field: &ds.timestamp_field,
            template: &ds.template,
            hidden: ds.hidden,
            allow_custom_routing: ds.allow_custom_routing,
            created_at_ms: ds.created_at_ms,
        });
        let meta = self
            .engine
            .create_restored_index(
                name,
                body.as_bytes(),
                restored_stream.as_ref(),
                data.is_split,
                primary_terms,
            )
            .map_err(|e| store_error(&e))?;
        if let Some(ds) = stream {
            self.created_streams
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(name.clone(), ds.name.clone());
        }
        // The index goes again unless the restore ends (also when the request is dropped).
        let mut discard = DiscardOnDrop {
            engine: &self.engine,
            name: name.clone(),
            stream: stream.map(|ds| ds.name.clone()),
            armed: true,
        };

        if data.is_split {
            for unit in &data.units {
                self.restore_one_unit(
                    repo,
                    UnitRestore {
                        name,
                        uuid: meta.uuid,
                        unit: unit.shard,
                        commit: &unit.commit,
                        files: &unit.files,
                    },
                    clustered,
                )
                .await?;
            }
        } else {
            self.restore_one_unit(
                repo,
                UnitRestore {
                    name,
                    uuid: meta.uuid,
                    unit: 0,
                    commit: &data.commit,
                    files: &data.files,
                },
                clustered,
            )
            .await?;
        }

        let mut update = IndexSettingsUpdate::default().remove_extra("index.blocks.read");
        if clustered && wanted_replicas > 0 {
            update = update.with_number_of_replicas(wanted_replicas);
        }
        if let Some(blocks) = stored.get("blocks").and_then(Value::as_object) {
            for (key, value) in blocks {
                update = update.set_extra(key.clone(), value.as_str().unwrap_or("true").to_owned());
            }
        }
        self.engine
            .update_settings(name, update)
            .map_err(|e| store_error(&e))?;
        if stored.get("closed").and_then(Value::as_bool) == Some(true) {
            self.engine.close_index(name).map_err(|e| store_error(&e))?;
        }
        discard.armed = false;
        let (file_count, bytes) = if data.is_split {
            let fc: usize = data.units.iter().map(|u| u.files.len() + 1).sum();
            let b: u64 = data
                .units
                .iter()
                .map(|u| u.files.iter().map(|f| f.len).sum::<u64>() + u.commit.len() as u64)
                .sum();
            (fc, b)
        } else {
            (
                data.files.len() + 1,
                data.files.iter().map(|f| f.len).sum::<u64>() + data.commit.len() as u64,
            )
        };
        self.engine.snapshot_engine().note_restored(
            &meta.uuid.to_string(),
            RestoreNote {
                repository: data.repository.clone(),
                snapshot: data.snapshot.clone(),
                source_index: data.source_name.clone(),
                files: file_count,
                bytes,
                start_time_in_millis: began,
                stop_time_in_millis: now_millis(),
            },
        );
        Ok(())
    }
}

fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// The reason in an error answer of another node.
fn error_reason(body: &[u8], node: &str) -> String {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|v| {
            v.pointer("/error/reason")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .map_or_else(
            || format!("node [{node}] refused the call"),
            |r| format!("node [{node}]: {r}"),
        )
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

    fn select_indices(&self, patterns: &[String]) -> Vec<SnapshotIndexMeta> {
        self.select(patterns)
            .iter()
            .filter_map(|n| self.index_meta(n))
            .collect()
    }

    fn snapshot_index<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        index: &'a SnapshotIndexMeta,
    ) -> BoxFuture<'a, Result<UploadedIndex, SnapshotError>> {
        Box::pin(self.copy_unit(repo, index, 0))
    }

    fn snapshot_unit<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        index: &'a SnapshotIndexMeta,
        unit: u32,
    ) -> BoxFuture<'a, Result<UploadedIndex, SnapshotError>> {
        Box::pin(self.copy_unit(repo, index, unit))
    }

    fn restore_index<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        data: RestoredIndexData,
    ) -> BoxFuture<'a, Result<(), SnapshotError>> {
        Box::pin(async move { self.restore_inner(repo, &data).await })
    }

    fn discard_restored(&self, target: &str) {
        let stream = self
            .created_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(target)
            .cloned();
        discard_index(&self.engine, target, stream.as_deref());
    }

    fn check_restore_stream(&self, name: &str, backing: &[String]) -> Result<(), String> {
        let state = self.engine.store.current_state();
        if state.data_stream(name).is_some()
            || state.index_by_name(name).is_some()
            || state.alias(name).is_some()
        {
            return Err(format!(
                "cannot restore data stream [{name}] because a data stream, index or alias with the same name already exists in the cluster. Delete it or restore the data stream under a different name by providing a rename pattern and replacement name"
            ));
        }
        if let Some(existing) = backing.iter().find(|b| state.index_by_name(b).is_some()) {
            return Err(format!(
                "cannot restore the backing index [{existing}] of data stream [{name}] because an index with the same name already exists"
            ));
        }
        Ok(())
    }

    fn select_data_streams(&self, patterns: &[String]) -> Vec<SnapshotDataStream> {
        let wants_all = patterns.is_empty()
            || patterns
                .iter()
                .all(|p| p.trim().is_empty() || p.trim() == "_all" || p.trim() == "*");
        let mut streams = if wants_all {
            self.engine.get_data_streams(None)
        } else {
            let mut found = Vec::new();
            for p in patterns {
                let p = p.trim();
                if !p.is_empty() && !p.starts_with('-') {
                    found.extend(self.engine.get_data_streams(Some(p)));
                }
            }
            found
        };
        streams.sort_by(|a, b| a.name.cmp(&b.name));
        streams.dedup_by(|a, b| a.name == b.name);
        streams
            .iter()
            .map(|d| SnapshotDataStream {
                name: d.name.clone(),
                timestamp_field: d.timestamp_field.clone(),
                generation: d.generation,
                backing_indices: d.backing_indices.clone(),
                template: d.template.clone(),
                hidden: d.hidden,
                allow_custom_routing: d.allow_custom_routing,
                created_at_ms: d.created_at_ms,
            })
            .collect()
    }
}

fn open_index_message(name: &str) -> String {
    format!(
        "cannot restore index [{name}] because an open index with same name already exists in the cluster. Either close or delete the existing index or restore the index under a different name by providing a rename pattern and replacement name"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_guard_tracks_nested_active_snapshots() {
        let uuid = IndexUuid::from_bytes([0x77; 16]);
        assert!(!has_active_snapshot(uuid));
        let first = SnapshotGuard::enter(uuid);
        assert!(has_active_snapshot(uuid));
        let second = SnapshotGuard::enter(uuid);
        assert!(has_active_snapshot(uuid));
        drop(first);
        assert!(has_active_snapshot(uuid));
        drop(second);
        assert!(!has_active_snapshot(uuid));
    }
}
