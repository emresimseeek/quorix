//! Point in Time (`_search/point_in_time`) API DTOs and operations.
//!
//! Matches OpenSearch 3.10.1 endpoints:
//! - `POST /{index}/_search/point_in_time?keep_alive=...`
//! - `DELETE /_search/point_in_time` (body: `{ "pit_id": [...] }`) and `DELETE /_search/point_in_time/_all`
//! - `GET /_search/point_in_time/_all`

use std::sync::Arc;

use quorix_common::{CancellationToken, QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;
use quorix_query::AnalyzerRegistry;
use serde::{Deserialize, Serialize};

use crate::coordinator::LocalSearchCoordinator;
use crate::request::SearchRequest;
use crate::response::SearchResponse;
use crate::snapshot_registry::{PinnedSnapshot, SnapshotContextRegistry, parse_keep_alive};

/// Response returned by `POST /{index}/_search/point_in_time`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreatePitResponse {
    /// Opaque URL-safe PIT identifier.
    pub pit_id: String,
    /// Creation timestamp in Unix epoch milliseconds.
    pub creation_time: u64,
}

/// Request body accepted by `DELETE /_search/point_in_time`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletePitRequest {
    /// List of PIT identifiers to close.
    pub pit_id: Vec<String>,
}

/// Per-PIT deletion status inside [`DeletePitResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletePitEntry {
    /// Closed (or attempted) PIT identifier.
    pub pit_id: String,
    /// Whether the PIT existed and was successfully removed.
    pub successful: bool,
}

/// Response returned by `DELETE /_search/point_in_time` and `DELETE /_search/point_in_time/_all`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletePitResponse {
    /// Per-PIT deletion outcomes.
    pub pits: Vec<DeletePitEntry>,
}

/// Active PIT metadata entry inside [`ListAllPitsResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PitListEntry {
    /// Opaque URL-safe PIT identifier.
    pub pit_id: String,
    /// Creation timestamp in Unix epoch milliseconds.
    pub creation_time: u64,
    /// Configured `keep_alive` TTL in milliseconds.
    pub keep_alive: u64,
}

/// Response returned by `GET /_search/point_in_time/_all`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListAllPitsResponse {
    /// All currently active (non-expired) PIT contexts.
    pub pits: Vec<PitListEntry>,
}

/// Creates a new Point in Time snapshot pinning `segments` for `keep_alive` under `sec`.
pub fn create_pit(
    registry: &SnapshotContextRegistry,
    indices: Vec<String>,
    segments: Vec<Arc<dyn SegmentReader>>,
    keep_alive: &str,
    sec: &SecurityContext,
) -> QuorixResult<CreatePitResponse> {
    let keep_alive_ms = parse_keep_alive(keep_alive)?;
    let pinned: PinnedSnapshot = Arc::new(segments);
    let (pit_id, creation_time) = registry.register_pit(indices, pinned, keep_alive_ms, sec)?;
    Ok(CreatePitResponse {
        pit_id,
        creation_time,
    })
}

/// Deletes the specified PIT contexts owned by `sec`.
pub fn delete_pit(
    registry: &SnapshotContextRegistry,
    pit_ids: &[String],
    sec: &SecurityContext,
) -> QuorixResult<DeletePitResponse> {
    let mut pits = Vec::with_capacity(pit_ids.len());
    for pit_id in pit_ids {
        // One that is gone already counts as closed, as in OpenSearch.
        registry.remove_pit(pit_id, sec)?;
        pits.push(DeletePitEntry {
            pit_id: pit_id.clone(),
            successful: true,
        });
    }
    Ok(DeletePitResponse { pits })
}

/// Deletes all open PIT contexts (`DELETE /_search/point_in_time/_all`).
#[must_use]
pub fn delete_all_pits(registry: &SnapshotContextRegistry) -> DeletePitResponse {
    let ids = registry.remove_all_pits();
    let pits = ids
        .into_iter()
        .map(|pit_id| DeletePitEntry {
            pit_id,
            successful: true,
        })
        .collect();
    DeletePitResponse { pits }
}

/// Lists all currently active (non-expired) PIT contexts (`GET /_search/point_in_time/_all`).
#[must_use]
pub fn list_all_pits(registry: &SnapshotContextRegistry) -> ListAllPitsResponse {
    let pits = registry
        .list_pit_metadata()
        .into_iter()
        .map(|m| PitListEntry {
            pit_id: m.pit_id,
            creation_time: m.creation_time_ms,
            keep_alive: m.keep_alive_ms,
        })
        .collect();
    ListAllPitsResponse { pits }
}

impl LocalSearchCoordinator {
    /// Executes a [`SearchRequest`] targeting a pinned Point in Time snapshot referenced by
    /// `request.pit`.
    ///
    /// Automatically refreshes the PIT's `keep_alive` TTL, verifies principal/tenant ownership,
    /// and appends `_shard_doc ASC` as a deterministic tie-breaker so `search_after` pagination
    /// never duplicates or misses documents even while the live index merges or ingests new docs.
    pub fn search_with_pit(
        &self,
        registry: &SnapshotContextRegistry,
        request: &SearchRequest,
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        cancel: CancellationToken,
    ) -> QuorixResult<SearchResponse> {
        let pit_ref = request
            .pit
            .as_ref()
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "search_with_pit requires SearchRequest::pit to be set".to_owned(),
            })?;

        let (snapshot, _indices, _creation_time) =
            registry.checkout_pit_and_refresh(&pit_ref.id, pit_ref.keep_alive.as_deref(), sec)?;

        self.search_with_tiebreaker(snapshot.as_slice(), request, analyzers, sec, cancel, true)
    }
}
