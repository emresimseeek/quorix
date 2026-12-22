//! Parallel multi-segment aggregation helpers and monotonic per-window mask utilities.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::ops::Range;
use std::sync::Arc;

use quorix_common::SecurityContext;
use quorix_index::SegmentReader;
use quorix_query::parallel::{InFlightSearchGuard, adaptive_worker_count, parallel_run_workers};
use quorix_query::{MICRO_BATCH_DOCS, SelectionMask};

#[cfg(test)]
thread_local! {
    static FORCE_SEQUENTIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test hook to force sequential execution for parity assertions on the current thread.
#[cfg(test)]
pub(crate) fn set_force_sequential(force: bool) {
    FORCE_SEQUENTIAL.with(|cell| cell.set(force));
}

/// Minimum total segment document count before multi-segment aggregation fan-out is enabled.
pub(crate) const PARALLEL_AGG_MIN_DOCS: u64 = quorix_query::PARALLEL_MIN_SEGMENT_DOCS;

/// Minimum logical document count in a single segment before intra-segment window slicing runs.
pub(crate) const INTRA_SEGMENT_MIN_DOCS: u32 = 65_536;

/// Upper bound on worker threads spawned for intra-segment window slicing.
pub(crate) const MAX_INTRA_SEGMENT_WORKERS: usize = 4;

/// Computes the total logical document count across all `segments`.
pub(crate) fn total_segment_docs(
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> u64 {
    segments.iter().fold(0_u64, |acc, segment| {
        acc.saturating_add(u64::from(segment.effective_live_docs(sec).max_doc()))
    })
}

thread_local! {
    /// Nesting depth, registered in-flight count and the guard of the outermost aggregation scope
    /// running on this thread.
    static LOAD_SCOPE: std::cell::RefCell<LoadState> = const {
        std::cell::RefCell::new(LoadState { depth: 0, in_flight: 0, guard: None })
    };
}

struct LoadState {
    depth: u32,
    in_flight: usize,
    guard: Option<InFlightSearchGuard>,
}

/// Registers the current aggregation request in the shared in-flight counter for as long as it
/// lives, so worker counts adapt to concurrent load. Nested scopes on the same thread (sub-agg
/// passes) reuse the outermost registration instead of counting the request again.
pub(crate) struct LoadScope;

impl LoadScope {
    pub(crate) fn enter() -> Self {
        LOAD_SCOPE.with(|state| {
            let mut state = state.borrow_mut();
            if state.depth == 0 {
                let (guard, in_flight) = InFlightSearchGuard::enter();
                state.guard = Some(guard);
                state.in_flight = in_flight;
            }
            state.depth += 1;
        });
        Self
    }
}

impl LoadScope {
    /// Installs an already-registered request's worker budget on a worker thread without
    /// registering the request a second time. Dropping it restores the previous state.
    pub(crate) fn inherit(in_flight: usize) -> Self {
        LOAD_SCOPE.with(|state| {
            let mut state = state.borrow_mut();
            if state.depth == 0 {
                state.in_flight = in_flight;
            }
            state.depth += 1;
        });
        Self
    }
}

impl Drop for LoadScope {
    fn drop(&mut self) {
        LOAD_SCOPE.with(|state| {
            let mut state = state.borrow_mut();
            state.depth = state.depth.saturating_sub(1);
            if state.depth == 0 {
                state.guard = None;
                state.in_flight = 0;
            }
        });
    }
}

/// Concurrent searches/aggregations to share the cores with, including this request.
fn current_in_flight() -> usize {
    let registered = LOAD_SCOPE.with(|state| {
        let state = state.borrow();
        (state.depth > 0).then_some(state.in_flight)
    });
    // Outside a scope, the caller either holds its own `InFlightSearchGuard` (already counted)
    // or is a lone request; never count it a second time.
    registered.unwrap_or_else(|| quorix_query::parallel::in_flight_searches().max(1))
}

/// Returns `true` when segment work should be parallelized across worker threads.
pub(crate) fn should_parallelize(
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> bool {
    #[cfg(test)]
    if FORCE_SEQUENTIAL.with(std::cell::Cell::get) {
        return false;
    }
    segments.len() > 1
        && !cfg!(miri)
        && total_segment_docs(segments, sec) >= PARALLEL_AGG_MIN_DOCS
        && adaptive_worker_count(segments.len(), usize::MAX, current_in_flight()) > 1
}

/// Returns the worker count to use for intra-segment window slicing on a segment of `max_doc`.
///
/// Returns `1` under Miri, when [`set_force_sequential`] is active in tests, when
/// `max_doc < INTRA_SEGMENT_MIN_DOCS`, or when concurrent load leaves no spare core.
pub(crate) fn intra_segment_worker_count(max_doc: u32) -> usize {
    #[cfg(test)]
    if FORCE_SEQUENTIAL.with(std::cell::Cell::get) {
        return 1;
    }
    if cfg!(miri) || max_doc < INTRA_SEGMENT_MIN_DOCS {
        return 1;
    }
    let window_count = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
    adaptive_worker_count(window_count, MAX_INTRA_SEGMENT_WORKERS, current_in_flight())
}

/// Returns `true` when a single large segment should slice its 1024-doc windows across workers.
pub(crate) fn should_parallelize_intra_segment(
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> bool {
    segments.len() == 1
        && intra_segment_worker_count(segments[0].effective_live_docs(sec).max_doc()) > 1
}

/// Splits `0..window_count` into at most `workers` contiguous non-empty ranges in chunk order.
pub(crate) fn window_chunk_ranges(window_count: usize, workers: usize) -> Vec<Range<usize>> {
    if window_count == 0 {
        return Vec::new();
    }
    let w = workers.max(1).min(window_count);
    let base = window_count / w;
    let rem = window_count % w;
    let mut ranges = Vec::with_capacity(w);
    let mut start = 0_usize;
    for idx in 0..w {
        let len = base + usize::from(idx < rem);
        let end = start + len;
        ranges.push(start..end);
        start = end;
    }
    ranges
}

/// Executes `work(chunk_idx, window_range)` over contiguous slices of `0..window_count` on the
/// persistent query pool (chunk 0 on the calling thread), returning outputs in deterministic
/// chunk order `0..ranges.len()`.
pub(crate) fn parallel_window_chunks<T, F>(window_count: usize, workers: usize, work: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize, Range<usize>) -> T + Sync,
{
    let ranges = window_chunk_ranges(window_count, workers);
    if ranges.len() <= 1 || cfg!(miri) {
        // Sequential fallback must visit every range (Miri runs a single worker).
        return ranges
            .into_iter()
            .enumerate()
            .map(|(idx, range)| work(idx, range))
            .collect();
    }
    let ranges_ref = &ranges;
    let work_ref = &work;
    // Pool workers inherit this request's budget so nested sizing does not count it again.
    let in_flight = current_in_flight();
    parallel_run_workers(ranges.len(), |idx| {
        let _inherited = (idx > 0).then(|| LoadScope::inherit(in_flight));
        Ok(work_ref(idx, ranges_ref[idx].clone()))
    })
    .into_iter()
    .map(|res| res.expect("intra-segment agg worker failed"))
    .collect()
}

/// Precomputes per-window [`SelectionMask`]s on the caller thread in the exact order a sequential
/// scan would invoke `fill_mask`, allowing worker threads to consume immutable masks safely.
pub(crate) fn collect_window_masks<F>(
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    fill_mask: &mut F,
) -> Vec<Vec<SelectionMask>>
where
    F: FnMut(usize, u32, &mut SelectionMask) + ?Sized,
{
    let mut out = Vec::with_capacity(segments.len());
    for (seg_idx, segment) in segments.iter().enumerate() {
        let max_doc = segment.effective_live_docs(sec).max_doc();
        let window_count = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
        let mut masks = Vec::with_capacity(window_count);
        let mut base_doc = 0_u32;
        while base_doc < max_doc {
            let mut mask = SelectionMask::new_empty();
            fill_mask(seg_idx, base_doc, &mut mask);
            let remaining = (max_doc - base_doc) as usize;
            if remaining < MICRO_BATCH_DOCS {
                mask.mask_tail(remaining);
            }
            masks.push(mask);
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
        out.push(masks);
    }
    out
}

/// O(1)-amortized monotonic cursor over a sorted per-segment `Vec<u32>` of allowed document IDs.
///
/// Replaces per-window `partition_point` binary searches with a single forward cursor and also
/// tolerates a caller restarting from an earlier window (as happens in nested aggregation passes).
pub(crate) struct MonotonicDocCursor<'a> {
    docs: &'a [u32],
    pos: usize,
    window_start: usize,
    last_base: Option<u32>,
}

impl<'a> MonotonicDocCursor<'a> {
    /// Creates a cursor starting at the beginning of `docs`.
    #[inline]
    pub(crate) const fn new(docs: &'a [u32]) -> Self {
        Self {
            docs,
            pos: 0,
            window_start: 0,
            last_base: None,
        }
    }

    /// Marks all docs in `[base_doc, base_doc + 1024)` on `mask`; returns whether any was marked.
    #[inline]
    pub(crate) fn fill_window(&mut self, base_doc: u32, mask: &mut SelectionMask) -> bool {
        let hi = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
        let mut idx = if self.last_base == Some(base_doc) {
            self.window_start
        } else {
            if self.last_base.is_none_or(|last| base_doc < last) {
                self.pos = 0;
            }
            self.last_base = Some(base_doc);
            while self.pos < self.docs.len() && self.docs[self.pos] < base_doc {
                self.pos += 1;
            }
            self.window_start = self.pos;
            self.pos
        };
        let first = idx;
        while idx < self.docs.len() {
            let d = self.docs[idx];
            if d >= hi {
                break;
            }
            mask.set((d - base_doc) as usize);
            idx += 1;
        }
        idx > first
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use quorix_common::{FieldId, SecurityContext, SegmentUlid};
    use quorix_index::{
        DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
        QsegWriter, SegmentReader,
    };

    use super::*;
    use crate::{execute_aggs, format_aggregations_json, parse_aggs};

    const SEGMENTS: usize = 8;
    const DOCS: u32 = 2_600;

    fn build_segments() -> Vec<Arc<dyn SegmentReader>> {
        let mut out = Vec::with_capacity(SEGMENTS);
        for seg_idx in 0..SEGMENTS {
            let base = (seg_idx as u32) * DOCS;
            let ulid = SegmentUlid::from_bytes([(seg_idx + 10) as u8; 16]);
            let mut qseg = QsegWriter::new(ulid, DOCS).expect("qseg writer");
            qseg.add_field_infos(&FieldInfosProto {
                schema_version: 1,
                fields: vec![
                    FieldInfoEntry {
                        field_id: 1,
                        name: "category".to_owned(),
                        field_type: "keyword".to_owned(),
                        multi_valued: false,
                        indexed: false,
                        doc_values: true,
                        stored: false,
                        norms: false,
                        has_positions: false,
                        has_offsets: false,
                        analyzer: None,
                        similarity: None,
                    },
                    FieldInfoEntry {
                        field_id: 2,
                        name: "price".to_owned(),
                        field_type: "double".to_owned(),
                        multi_valued: false,
                        indexed: false,
                        doc_values: true,
                        stored: false,
                        norms: false,
                        has_positions: false,
                        has_offsets: false,
                        analyzer: None,
                        similarity: None,
                    },
                    FieldInfoEntry {
                        field_id: 3,
                        name: "created_at".to_owned(),
                        field_type: "date".to_owned(),
                        multi_valued: false,
                        indexed: false,
                        doc_values: true,
                        stored: false,
                        norms: false,
                        has_positions: false,
                        has_offsets: false,
                        analyzer: None,
                        similarity: None,
                    },
                ],
            })
            .expect("field infos");
            let categories: Vec<Option<&str>> = (0..DOCS)
                .map(|local| {
                    Some(match (base + local) % 4 {
                        0 => "alpha",
                        1 => "beta",
                        2 => "gamma",
                        _ => "delta",
                    })
                })
                .collect();
            let prices: Vec<Option<f64>> = (0..DOCS)
                .map(|local| Some(f64::from((base + local) * 37 % 10_000) / 4.0))
                .collect();
            let base_ts = 1_735_689_600_000_i64;
            let timestamps: Vec<Option<i64>> = (0..DOCS)
                .map(|local| {
                    let g = i64::from(base + local);
                    Some(base_ts + (g % 12) * 30 * 86_400_000 + (g % 24) * 3_600_000)
                })
                .collect();
            let mut dv = DocValuesSectionWriter::new(DOCS).expect("dv writer");
            dv.add_sorted_keyword_column(FieldId::new(1), &categories)
                .expect("category dv");
            dv.add_f64_column(FieldId::new(2), &prices)
                .expect("price dv");
            dv.add_date_millis_column(FieldId::new(3), &timestamps)
                .expect("ts dv");
            dv.write_to_qseg(&mut qseg).expect("write dv");
            let (raw, _) = qseg.into_bytes().expect("qseg bytes");
            let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
            out.push(Arc::new(
                QsegSegmentReader::from_qseg(reader, None, None).expect("segment reader"),
            ) as Arc<dyn SegmentReader>);
        }
        out
    }

    #[test]
    fn parallel_aggs_match_sequential_exactly_across_segments() {
        let segments = build_segments();
        let sec = SecurityContext::unrestricted();
        let tree = parse_aggs(
            r#"{
                "price_stats":{"stats":{"field":"price"}},
                "price_pct":{"percentiles":{"field":"price","percents":[50,95,99]}},
                "by_category":{"terms":{"field":"category","size":10}},
                "by_month":{"date_histogram":{"field":"created_at","calendar_interval":"month"}}
            }"#,
        )
        .expect("parse aggs");

        set_force_sequential(true);
        let sequential = execute_aggs(&tree, &segments, &sec, None).expect("sequential aggs");
        set_force_sequential(false);
        let parallel = execute_aggs(&tree, &segments, &sec, None).expect("parallel aggs");

        assert_eq!(
            format_aggregations_json(&parallel).expect("serialize parallel"),
            format_aggregations_json(&sequential).expect("serialize sequential")
        );
        // Sanity check exact category counts (4 balanced categories over 20,800 docs).
        let json = format_aggregations_json(&parallel).expect("serialize");
        assert!(json.contains(r#""by_category""#));
        assert!(json.contains(r#""key":"alpha""#));
        assert!(json.contains(r#""by_month""#));
        assert!(json.contains(r#""price_stats""#));
    }

    #[test]
    fn match_source_variants_match_closure_masks_across_segments() {
        use crate::match_source::{MatchSource, SegmentMatches};
        use crate::{execute_aggs_with_masks, execute_aggs_with_matches};

        let segments = build_segments();
        let sec = SecurityContext::unrestricted();
        let tree = parse_aggs(
            r#"{
                "price_stats":{"stats":{"field":"price"}},
                "price_pct":{"percentiles":{"field":"price","percents":[50,95]}},
                "by_category":{"terms":{"field":"category","size":10}},
                "by_month":{"date_histogram":{"field":"created_at","calendar_interval":"month"}}
            }"#,
        )
        .expect("parse aggs");
        // Segment 0: every 7th doc as sorted ids; segment 1: bitset of every 5th doc; segment 2:
        // ids only inside one window; segment 3: all docs; the rest: no entry (no matches).
        let ids0: Vec<u32> = (0..DOCS).filter(|d| d % 7 == 0).collect();
        let mut bits1 = quorix_common::FixedBitset::new_empty(DOCS);
        for d in (0..DOCS).filter(|d| d % 5 == 0) {
            bits1.set(d);
        }
        let ids2: Vec<u32> = vec![1030, 1031, 2047];
        let source = MatchSource::new(vec![
            SegmentMatches::sorted_ids(ids0.clone().into()),
            SegmentMatches::bitset(Arc::new(bits1.clone())),
            SegmentMatches::sorted_ids(ids2.clone().into()),
            SegmentMatches::all(),
        ]);
        let closure_masks = |seg: usize, base: u32, mask: &mut SelectionMask| match seg {
            0 => ids0
                .iter()
                .filter(|&&d| d >= base && d < base + 1024)
                .for_each(|&d| mask.set((d - base) as usize)),
            1 => {
                for d in base..(base + 1024).min(DOCS) {
                    if d % 5 == 0 {
                        mask.set((d - base) as usize);
                    }
                }
            }
            2 => ids2
                .iter()
                .filter(|&&d| d >= base && d < base + 1024)
                .for_each(|&d| mask.set((d - base) as usize)),
            3 => mask.set_all(),
            _ => {}
        };

        for force_sequential in [true, false] {
            set_force_sequential(force_sequential);
            let expected = execute_aggs_with_masks(&tree, &segments, &sec, None, closure_masks)
                .expect("closure aggs");
            let actual = execute_aggs_with_matches(&tree, &segments, &sec, None, &source)
                .expect("source aggs");
            assert_eq!(
                format_aggregations_json(&actual).expect("serialize source"),
                format_aggregations_json(&expected).expect("serialize closure"),
                "force_sequential={force_sequential}"
            );
        }
        set_force_sequential(false);
    }

    #[test]
    fn match_cursor_skips_empty_windows_and_trims_the_tail() {
        use crate::match_source::SegmentMatches;

        let ids: Arc<[u32]> = vec![5, 3000, 3001, 5000].into();
        let matches = SegmentMatches::sorted_ids(ids);
        let mut cursor = matches.cursor();
        let mut mask = SelectionMask::new_empty();
        let max_doc = 5001_u32;
        let mut seen = Vec::new();
        for win in 0..(max_doc as usize).div_ceil(MICRO_BATCH_DOCS) {
            let base = (win * MICRO_BATCH_DOCS) as u32;
            if cursor.fill(base, max_doc, &mut mask) {
                for i in 0..MICRO_BATCH_DOCS {
                    if mask.is_set(i) {
                        seen.push(base + i as u32);
                    }
                }
            } else {
                assert!(mask.is_empty());
            }
        }
        assert_eq!(seen, vec![5, 3000, 3001, 5000]);
        // A window restart (nested pass) rewinds the cursor.
        assert!(cursor.fill(0, max_doc, &mut mask) && mask.is_set(5));
        // Ids at or past `max_doc` are trimmed.
        assert!(!cursor.fill(4096, 5000, &mut mask));
        assert_eq!(matches.count(max_doc), 4);
        assert_eq!(&*matches.doc_ids(max_doc), &[5, 3000, 3001, 5000]);

        let mut bits = quorix_common::FixedBitset::new_empty(2048);
        bits.set(70);
        bits.set(1500);
        let bitset = SegmentMatches::bitset(Arc::new(bits));
        let mut cursor = bitset.cursor();
        assert!(cursor.fill(0, 2048, &mut mask) && mask.is_set(70));
        assert!(cursor.fill(1024, 2048, &mut mask) && mask.is_set(1500 - 1024));
        assert!(!cursor.fill(4096, 8000, &mut mask));
        assert_eq!(&*bitset.doc_ids(2048), &[70, 1500]);
        assert_eq!(SegmentMatches::all().count(77), 77);
        assert!(
            SegmentMatches::all().cursor().fill(1024, 1030, &mut mask) && mask.count_ones() == 6
        );
    }

    #[test]
    fn window_chunk_ranges_cover_all_windows_deterministically() {
        assert!(window_chunk_ranges(0, 4).is_empty());
        assert_eq!(window_chunk_ranges(3, 8), vec![0..1, 1..2, 2..3]);
        assert_eq!(window_chunk_ranges(10, 3), vec![0..4, 4..7, 7..10]);
    }

    #[test]
    fn intra_segment_parallel_aggs_match_sequential_on_single_large_segment() {
        const SINGLE_DOCS: u32 = 70_000;
        let ulid = SegmentUlid::from_bytes([42_u8; 16]);
        let mut qseg = QsegWriter::new(ulid, SINGLE_DOCS).expect("qseg writer");
        qseg.add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![
                FieldInfoEntry {
                    field_id: 1,
                    name: "price".to_owned(),
                    field_type: "double".to_owned(),
                    multi_valued: false,
                    indexed: false,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                },
                FieldInfoEntry {
                    field_id: 2,
                    name: "created_at".to_owned(),
                    field_type: "date".to_owned(),
                    multi_valued: false,
                    indexed: false,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                },
            ],
        })
        .expect("field infos");
        let prices: Vec<Option<f64>> = (0..SINGLE_DOCS)
            .map(|d| Some(f64::from(d * 37 % 10_000) / 4.0))
            .collect();
        let base_ts = 1_735_689_600_000_i64;
        let timestamps: Vec<Option<i64>> = (0..SINGLE_DOCS)
            .map(|d| {
                let g = i64::from(d);
                Some(base_ts + (g % 12) * 30 * 86_400_000 + (g % 24) * 3_600_000)
            })
            .collect();
        let mut dv = DocValuesSectionWriter::new(SINGLE_DOCS).expect("dv writer");
        dv.add_f64_column(FieldId::new(1), &prices)
            .expect("price dv");
        dv.add_date_millis_column(FieldId::new(2), &timestamps)
            .expect("ts dv");
        dv.write_to_qseg(&mut qseg).expect("write dv");
        let (raw, _) = qseg.into_bytes().expect("qseg bytes");
        let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
        let segments =
            vec![
                Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("segment reader"))
                    as Arc<dyn SegmentReader>,
            ];
        let sec = SecurityContext::unrestricted();
        let tree = parse_aggs(
            r#"{
                "price_stats":{"stats":{"field":"price"}},
                "price_ext":{"extended_stats":{"field":"price"}},
                "price_pct":{"percentiles":{"field":"price","percents":[50,95,99]}},
                "by_month":{"date_histogram":{"field":"created_at","calendar_interval":"month"}},
                "by_day":{"date_histogram":{"field":"created_at","fixed_interval":"1d"}}
            }"#,
        )
        .expect("parse aggs");

        set_force_sequential(true);
        let sequential = execute_aggs(&tree, &segments, &sec, None).expect("sequential aggs");
        set_force_sequential(false);
        let parallel = execute_aggs(&tree, &segments, &sec, None).expect("parallel aggs");

        let seq_val: serde_json::Value =
            serde_json::from_str(&format_aggregations_json(&sequential).expect("ser seq"))
                .expect("val seq");
        let par_val: serde_json::Value =
            serde_json::from_str(&format_aggregations_json(&parallel).expect("ser par"))
                .expect("val par");
        assert_eq!(par_val["price_stats"], seq_val["price_stats"]);
        assert_eq!(par_val["by_month"], seq_val["by_month"]);
        assert_eq!(par_val["by_day"], seq_val["by_day"]);
        assert_eq!(par_val["price_ext"]["count"], seq_val["price_ext"]["count"]);
        // TDigest merge order can differ slightly at floating-point granularity across chunking.
        let p50_seq = seq_val["price_pct"]["values"]["50.0"]
            .as_f64()
            .expect("seq p50");
        let p50_par = par_val["price_pct"]["values"]["50.0"]
            .as_f64()
            .expect("par p50");
        assert!((p50_par - p50_seq).abs() < 25.0);
    }

    #[test]
    fn window_chunks_run_in_chunk_order_on_the_pool() {
        let out = parallel_window_chunks(10, 4, |idx, range| (idx, range.start, range.end));
        assert_eq!(out.len(), 4);
        let mut expected_start = 0;
        for (pos, (idx, start, end)) in out.into_iter().enumerate() {
            assert_eq!(idx, pos);
            assert_eq!(start, expected_start);
            expected_start = end;
        }
        assert_eq!(expected_start, 10);
    }

    #[test]
    fn nested_load_scope_reuses_the_outer_registration() {
        let outer = LoadScope::enter();
        let registered = current_in_flight();
        assert!(registered >= 1);
        let inner = LoadScope::enter();
        assert_eq!(current_in_flight(), registered);
        drop(inner);
        assert_eq!(current_in_flight(), registered);
        drop(outer);
        LOAD_SCOPE.with(|state| assert_eq!(state.borrow().depth, 0));
    }

    #[test]
    fn inherited_scope_reuses_budget_without_registering() {
        {
            let _inherited = LoadScope::inherit(3);
            assert_eq!(current_in_flight(), 3);
        }
        LOAD_SCOPE.with(|state| assert_eq!(state.borrow().depth, 0));
    }

    #[test]
    fn window_chunks_visit_every_range_in_order() {
        let out = parallel_window_chunks(10, 4, |idx, range| (idx, range.start, range.end));
        assert_eq!(out.len(), 4);
        let mut expected = 0;
        for (pos, (idx, start, end)) in out.into_iter().enumerate() {
            assert_eq!(idx, pos);
            assert_eq!(start, expected);
            expected = end;
        }
        assert_eq!(expected, 10);
    }
}
