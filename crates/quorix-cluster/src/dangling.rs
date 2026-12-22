//! Dangling indices registry (`GET /_dangling`, `POST /_dangling/{uuid}`, `DELETE /_dangling/{uuid}`).
//!
//! Strictly 100% safe Rust.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;

use quorix_common::{QuorixError, QuorixResult};
use serde::{Deserialize, Serialize};

/// Metadata describing an on-disk index not currently present in `ClusterState`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DanglingIndexInfo {
    /// Logical index name recorded in the dangling index metadata.
    pub index_name: String,
    /// Stable UUID uniquely identifying the dangling index.
    pub index_uuid: String,
    /// Creation timestamp in Unix epoch milliseconds.
    pub creation_date_millis: u64,
    /// Node IDs holding on-disk copies of this dangling index.
    pub node_ids: Vec<String>,
}

#[derive(Debug, Default)]
struct DanglingState {
    entries: BTreeMap<String, DanglingIndexInfo>,
    disk_paths: BTreeMap<String, PathBuf>,
}

/// Thread-safe registry of dangling indices awaiting import or deletion.
#[derive(Debug, Default)]
pub struct DanglingIndicesManager {
    state: Mutex<DanglingState>,
}

impl DanglingIndicesManager {
    /// Creates an empty dangling indices registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or updates a dangling index entry in the registry.
    pub fn register_dangling(&self, info: DanglingIndexInfo) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.entries.insert(info.index_uuid.clone(), info);
    }

    /// Registers a dangling index along with its on-disk directory path so
    /// [`Self::delete_dangling`] removes the directory when deleted.
    pub fn register_dangling_with_path(&self, info: DanglingIndexInfo, path: PathBuf) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let uuid = info.index_uuid.clone();
        guard.entries.insert(uuid.clone(), info);
        guard.disk_paths.insert(uuid, path);
    }

    /// Lists all currently tracked dangling indices sorted by `index_uuid` (`GET /_dangling`).
    #[must_use]
    pub fn list_dangling(&self) -> Vec<DanglingIndexInfo> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.entries.values().cloned().collect()
    }

    /// Returns `true` if `uuid` is currently registered as a dangling index.
    #[must_use]
    pub fn is_dangling(&self, uuid: &str) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.entries.contains_key(uuid)
    }

    /// Imports a dangling index into cluster management (`POST /_dangling/{uuid}?accept_data_loss=true`).
    ///
    /// Fails with [`QuorixError::IllegalArgument`] (HTTP `400`) when `accept_data_loss` is `false`,
    /// and [`QuorixError::NotFound`] (HTTP `404`) when `uuid` is unknown.
    pub fn import_dangling(
        &self,
        uuid: &str,
        accept_data_loss: bool,
    ) -> QuorixResult<DanglingIndexInfo> {
        if !accept_data_loss {
            return Err(QuorixError::IllegalArgument {
                reason: "importing dangling index requires accept_data_loss=true".to_owned(),
            });
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.disk_paths.remove(uuid);
        guard
            .entries
            .remove(uuid)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "dangling_index".to_owned(),
                resource_id: uuid.to_owned(),
                reason: format!("dangling index [{uuid}] not found"),
            })
    }

    /// Deletes a dangling index and any registered on-disk directory
    /// (`DELETE /_dangling/{uuid}?accept_data_loss=true`).
    ///
    /// Fails with [`QuorixError::IllegalArgument`] (HTTP `400`) when `accept_data_loss` is `false`,
    /// and [`QuorixError::NotFound`] (HTTP `404`) when `uuid` is unknown.
    pub fn delete_dangling(
        &self,
        uuid: &str,
        accept_data_loss: bool,
    ) -> QuorixResult<DanglingIndexInfo> {
        if !accept_data_loss {
            return Err(QuorixError::IllegalArgument {
                reason: "deleting dangling index requires accept_data_loss=true".to_owned(),
            });
        }
        let (info, path) = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let info = guard
                .entries
                .remove(uuid)
                .ok_or_else(|| QuorixError::ResourceNotFound {
                    resource_type: "dangling_index".to_owned(),
                    resource_id: uuid.to_owned(),
                    reason: format!("dangling index [{uuid}] not found"),
                })?;
            let path = guard.disk_paths.remove(uuid);
            (info, path)
        };
        if let Some(dir) = path
            && dir.exists()
        {
            std::fs::remove_dir_all(&dir).map_err(|err| QuorixError::Internal {
                reason: format!(
                    "failed to remove dangling index directory [{}]: {err}",
                    dir.display()
                ),
                caused_by: None,
            })?;
        }
        Ok(info)
    }
}
