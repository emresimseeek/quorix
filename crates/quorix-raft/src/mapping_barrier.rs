//! Plane 2 per-index `mapping_version: u64` replica barrier and WAL frame applier helper.
//!
//! When a replica receives a Plane 2 WAL or checkpoint frame tagged with `mapping_version = N`
//! ahead of Raft metadata replication, it awaits [`MappingVersionBarrier::wait_for_version`]
//! (backed by per-index `tokio::sync::watch` channels — zero busy-polling) until the local
//! Raft state machine commits or installs a snapshot with `mapping_version >= N`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hashbrown::HashMap;
use quorix_common::{ClusterState, MetadataStore, QuorixError, QuorixResult};
use quorix_storage::StorageIo;
use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::mapping_delta::parse_field_type_str;
use crate::metadata_store::OpenRaftMetadataStore;

/// Per-index monotonic `mapping_version` barrier backed by `tokio::sync::watch`.
///
/// Cloning is cheap and shares the same underlying watch table across the state machine and
/// [`OpenRaftMetadataStore`].
#[derive(Clone, Default)]
pub struct MappingVersionBarrier {
    channels: Arc<Mutex<HashMap<String, watch::Sender<u64>>>>,
}

impl std::fmt::Debug for MappingVersionBarrier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.channels.lock().map(|g| g.len()).unwrap_or(0);
        f.debug_struct("MappingVersionBarrier")
            .field("tracked_indices", &count)
            .finish()
    }
}

impl MappingVersionBarrier {
    /// Creates an empty [`MappingVersionBarrier`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`MappingVersionBarrier`] seeded from all indices in `state`.
    #[must_use]
    pub fn from_cluster_state(state: &ClusterState) -> Self {
        let barrier = Self::new();
        barrier.sync_from_state(state);
        barrier
    }

    /// Monotonically records a committed `mapping_version` for `index_name` and wakes any
    /// waiters whose target version is now satisfied.
    pub fn record_version(&self, index_name: &str, version: u64) {
        let mut guard = self
            .channels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tx) = guard.get(index_name) {
            tx.send_if_modified(|current| {
                if version > *current {
                    *current = version;
                    true
                } else {
                    false
                }
            });
        } else {
            let (tx, _rx) = watch::channel(version);
            guard.insert(index_name.to_owned(), tx);
        }
    }

    /// Synchronizes all index mapping versions from a committed [`ClusterState`] snapshot.
    pub fn sync_from_state(&self, state: &ClusterState) {
        let mut guard = self
            .channels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for meta in state.indices.values() {
            let version = meta.mapping.version;
            if let Some(tx) = guard.get(&meta.name) {
                tx.send_if_modified(|current| {
                    if version > *current {
                        *current = version;
                        true
                    } else {
                        false
                    }
                });
            } else {
                let (tx, _rx) = watch::channel(version);
                guard.insert(meta.name.clone(), tx);
            }
        }
    }

    /// Returns the latest locally committed `mapping_version` observed for `index_name` (`0` if
    /// the index has not been seen yet).
    #[must_use]
    pub fn current_version(&self, index_name: &str) -> u64 {
        let guard = self
            .channels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(index_name).map_or(0, |tx| *tx.borrow())
    }

    /// Subscribes to monotonic `mapping_version` updates for `index_name`.
    #[must_use]
    pub fn subscribe(&self, index_name: &str) -> watch::Receiver<u64> {
        let mut guard = self
            .channels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tx) = guard.get(index_name) {
            tx.subscribe()
        } else {
            let (tx, rx) = watch::channel(0);
            guard.insert(index_name.to_owned(), tx);
            rx
        }
    }

    /// Suspends cleanly until `index_name` reaches at least `required_version`, or returns
    /// [`QuorixError::Timeout`] if `timeout` elapses first.
    ///
    /// Returns immediately with `Ok(current)` when `local_mapping_version >= required_version`.
    pub async fn wait_for_version(
        &self,
        index_name: &str,
        required_version: u64,
        timeout: Duration,
    ) -> QuorixResult<u64> {
        let mut rx = self.subscribe(index_name);
        let current = *rx.borrow_and_update();
        if current >= required_version {
            return Ok(current);
        }
        if timeout.is_zero() {
            return Err(mapping_version_timeout_error(
                index_name,
                required_version,
                current,
                timeout,
            ));
        }

        match tokio::time::timeout(timeout, rx.wait_for(|&v| v >= required_version)).await {
            Ok(Ok(val)) => Ok(*val),
            Ok(Err(_)) => Err(QuorixError::ServiceUnavailable {
                reason: format!(
                    "mapping_version barrier shut down while waiting for index '{index_name}' version {required_version}"
                ),
            }),
            Err(_) => {
                let latest = self.current_version(index_name);
                if latest >= required_version {
                    Ok(latest)
                } else {
                    Err(mapping_version_timeout_error(
                        index_name,
                        required_version,
                        latest,
                        timeout,
                    ))
                }
            }
        }
    }
}

fn mapping_version_timeout_error(
    index_name: &str,
    required_version: u64,
    current_version: u64,
    timeout: Duration,
) -> QuorixError {
    QuorixError::Timeout {
        reason: format!(
            "timed out after {timeout:?} waiting for index '{index_name}' mapping_version >= {required_version} (current: {current_version})"
        ),
    }
}

/// Plane 2 replica WAL / checkpoint frame tagged with the required `mapping_version`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plane2WalFrame {
    /// Target index name.
    pub index_name: String,
    /// Document identifier carried by this WAL frame.
    pub doc_id: String,
    /// Minimum Raft-committed `mapping_version` required before applying this frame.
    pub required_mapping_version: u64,
    /// Field name -> expected OpenSearch field type string present in the frame.
    pub fields: BTreeMap<String, String>,
}

/// Receipt emitted after a [`Plane2WalFrame`] clears the mapping barrier and validates cleanly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plane2ApplyReceipt {
    /// Target index name.
    pub index_name: String,
    /// Document identifier applied.
    pub doc_id: String,
    /// Local committed `mapping_version` observed when validating and applying the frame.
    pub applied_mapping_version: u64,
    /// Number of fields validated against the committed schema.
    pub verified_fields: usize,
}

/// Helper demonstrating a replica applying Plane 2 WAL / checkpoint frames behind the
/// `mapping_version` barrier so frames arriving ahead of Raft metadata wait cleanly instead of
/// failing with schema errors.
pub struct Plane2ReplicaWalApplier<S: StorageIo> {
    store: Arc<OpenRaftMetadataStore<S>>,
}

impl<S: StorageIo> Plane2ReplicaWalApplier<S> {
    /// Creates a new [`Plane2ReplicaWalApplier`] bound to the replica's metadata store.
    #[must_use]
    pub fn new(store: Arc<OpenRaftMetadataStore<S>>) -> Self {
        Self { store }
    }

    /// Awaits the replica's `mapping_version` barrier for `frame.required_mapping_version`, then
    /// validates every field in `frame.fields` against the committed index mapping.
    pub async fn apply_frame(
        &self,
        frame: &Plane2WalFrame,
        timeout: Duration,
    ) -> QuorixResult<Plane2ApplyReceipt> {
        let applied_version = self
            .store
            .wait_for_mapping_version(&frame.index_name, frame.required_mapping_version, timeout)
            .await?;

        let state = self.store.current_state();
        let index_meta = state
            .indices_by_name
            .get(&frame.index_name)
            .and_then(|uuid| state.indices.get(uuid))
            .ok_or_else(|| QuorixError::IndexNotFound {
                index: frame.index_name.clone(),
                index_uuid: None,
            })?;

        for (field_name, expected_type_str) in &frame.fields {
            let expected_type = parse_field_type_str(expected_type_str)?;
            let Some(existing) = index_meta.mapping.fields.get(field_name) else {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "missing field '{field_name}' in index '{}' at mapping_version {}",
                        frame.index_name, index_meta.mapping.version
                    ),
                });
            };
            if existing.field_type != expected_type {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "field type mismatch for '{field_name}' in index '{}': expected {:?}, found {:?}",
                        frame.index_name, expected_type, existing.field_type
                    ),
                });
            }
        }

        Ok(Plane2ApplyReceipt {
            index_name: frame.index_name.clone(),
            doc_id: frame.doc_id.clone(),
            applied_mapping_version: applied_version,
            verified_fields: frame.fields.len(),
        })
    }
}
