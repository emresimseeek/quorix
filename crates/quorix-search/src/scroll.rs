//! Scroll API (`_search?scroll=...`, `POST/GET /_search/scroll`, `DELETE /_search/scroll`)
//! built on top of the shared ref-counted [`SnapshotContextRegistry`].

use std::sync::Arc;

use quorix_common::{CancellationToken, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;
use quorix_query::{AnalyzerRegistry, TotalHits, TotalHitsRelation, TrackTotalHits};
use serde::{Deserialize, Serialize};

use crate::coordinator::LocalSearchCoordinator;
use crate::request::SearchRequest;
use crate::response::SearchResponse;
use crate::snapshot_registry::{
    PinnedSnapshot, ScrollCursorState, SnapshotContextRegistry, parse_keep_alive,
};

/// Request body accepted by `POST /_search/scroll` and `GET /_search/scroll`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrollNextRequest {
    /// Opaque URL-safe scroll identifier returned by the previous response.
    pub scroll_id: String,
    /// Optional `keep_alive` TTL refresh string (e.g., `"1m"`, `"30s"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scroll: Option<String>,
}

/// Request body accepted by `DELETE /_search/scroll`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClearScrollRequest {
    /// Scroll identifiers to close.
    pub scroll_id: Vec<String>,
}

/// Response returned by `DELETE /_search/scroll` and `DELETE /_search/scroll/_all`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClearScrollResponse {
    /// Whether the clear operation succeeded.
    pub succeeded: bool,
    /// Number of open scroll contexts freed.
    pub num_freed: usize,
}

/// Response returned by `create_scroll` and `next_scroll`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScrollSearchResponse {
    /// Opaque URL-safe scroll identifier (`_scroll_id` in OpenSearch JSON).
    pub scroll_id: String,
    /// Standard search response payload for this batch.
    pub response: SearchResponse,
}

/// Clears the specified Scroll contexts owned by `sec`.
pub fn clear_scroll(
    registry: &SnapshotContextRegistry,
    scroll_ids: &[String],
    sec: &SecurityContext,
) -> QuorixResult<ClearScrollResponse> {
    let mut num_freed = 0_usize;
    for scroll_id in scroll_ids {
        if registry.remove_scroll(scroll_id, sec)? {
            num_freed += 1;
        }
    }
    Ok(ClearScrollResponse {
        succeeded: true,
        num_freed,
    })
}

/// Clears all open Scroll contexts (`DELETE /_search/scroll/_all`).
#[must_use]
pub fn clear_all_scrolls(registry: &SnapshotContextRegistry) -> ClearScrollResponse {
    let num_freed = registry.remove_all_scrolls();
    ClearScrollResponse {
        succeeded: true,
        num_freed,
    }
}

impl LocalSearchCoordinator {
    /// Opens a new Scroll context pinning `segments` for `keep_alive` and returns the first batch
    /// together with its opaque `_scroll_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn create_scroll(
        &self,
        registry: &SnapshotContextRegistry,
        request: &SearchRequest,
        segments: Vec<Arc<dyn SegmentReader>>,
        keep_alive: &str,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        cancel: CancellationToken,
    ) -> QuorixResult<ScrollSearchResponse> {
        let keep_alive_ms = parse_keep_alive(keep_alive)?;
        let pinned: PinnedSnapshot = Arc::new(segments);

        // Execute the first batch with deterministic `_shard_doc` tie-breaker enabled.
        let mut base_request = request.clone();
        base_request.from = 0;
        base_request.search_after = None;

        let first_response = self.search_with_tiebreaker(
            pinned.as_slice(),
            &base_request,
            analyzers,
            sec,
            cancel,
            true,
        )?;

        let last_sort_values = first_response.hits.last().map(|h| h.sort.clone());
        let exhausted =
            first_response.hits.is_empty() || first_response.hits.len() < base_request.size;

        let cursor = ScrollCursorState {
            request: base_request,
            last_sort_values,
            exhausted,
            total_hits: Some(first_response.total_hits),
            attachment: None,
        };

        let scroll_id = registry.register_scroll(pinned, keep_alive_ms, cursor, sec)?;

        Ok(ScrollSearchResponse {
            scroll_id,
            response: first_response,
        })
    }

    /// Advances an existing Scroll context, returning the next deterministic batch over the
    /// pinned snapshot with 0 duplicates and 0 misses.
    pub fn next_scroll(
        &self,
        registry: &SnapshotContextRegistry,
        scroll_id: &str,
        keep_alive: Option<&str>,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        cancel: CancellationToken,
    ) -> QuorixResult<ScrollSearchResponse> {
        let checkout = registry.checkout_scroll_and_refresh(scroll_id, keep_alive, sec)?;

        if checkout.cursor.exhausted {
            let total_hits = checkout.cursor.total_hits.unwrap_or(TotalHits {
                value: 0,
                relation: TotalHitsRelation::Eq,
            });
            return Ok(ScrollSearchResponse {
                scroll_id: scroll_id.to_owned(),
                response: SearchResponse {
                    took_ms: 0,
                    timed_out: false,
                    total_hits,
                    max_score: None,
                    hits: Vec::new(),
                    rag_answer: None,
                },
            });
        }

        let mut next_req = checkout.cursor.request;
        next_req.from = 0;
        next_req.search_after = checkout.cursor.last_sort_values.clone();
        if checkout.cursor.total_hits.is_some() {
            next_req.track_total_hits = TrackTotalHits::Count(0);
        }

        let mut batch = self.search_with_tiebreaker(
            checkout.segments.as_slice(),
            &next_req,
            analyzers,
            sec,
            cancel,
            true,
        )?;

        // Preserve the original total_hits count reported on the initial scroll batch.
        if let Some(total) = checkout.cursor.total_hits {
            batch.total_hits = total;
        }

        let next_exhausted = batch.hits.is_empty() || batch.hits.len() < next_req.size;
        let next_cursor = if batch.hits.is_empty() {
            checkout.cursor.last_sort_values
        } else {
            batch.hits.last().map(|h| h.sort.clone())
        };

        registry.update_scroll_cursor(scroll_id, next_cursor, next_exhausted);

        Ok(ScrollSearchResponse {
            scroll_id: scroll_id.to_owned(),
            response: batch,
        })
    }
}
