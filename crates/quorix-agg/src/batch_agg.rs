//! Single-pass batched execution for nested bucket and metric aggregations.
//!
//! Instead of partitioning documents into per-bucket `Vec<u32>` lists and re-scanning segments
//! once per bucket (`O(buckets)` passes), this engine traverses each segment once in 1024-doc
//! windows ([`MICRO_BATCH_DOCS`]). Each parent bucket node maps `(doc, parent_ord)` to a compact
//! `child_ord` and forwards the `(rel_doc, child_ord)` batch to its children. Every referenced
//! Doc Values column is decoded at most once per 1024-doc batch and shared across all nodes in
//! the subtree.
//!
//! Memory for heavy per-ordinal accumulators (`cardinality`, `percentiles`, `top_hits`, and
//! fallback document lists for unsupported direct children) is allocated lazily on the first
//! document reaching that ordinal and accounted against [`AggMemoryTracker`].
//!
//! Bit-equality with the reference path is preserved by visiting segments, 1024-doc windows, and
//! documents in ascending order and updating floating-point sums with [`kahan_add`].

use std::collections::BTreeMap;
use std::sync::Arc;

use hashbrown::{HashMap, HashSet};
use jiff::tz::TimeZone;
use quorix_common::{FixedBitset, QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};
use quorix_query::{
    AnalyzerRegistry, MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, Query, QueryExecOptions, SelectionMask,
    execute_query_to_bitset,
};

use crate::ast::{
    AggKind, AggResult, AggSpec, AggTree, AsString, BucketKey, CardinalitySpec,
    DEFAULT_FILTERS_OTHER_BUCKET_KEY, DateBound, DateHistogramBucket, DateHistogramResult,
    DateHistogramSpec, DateRangeBucket, DateRangeResult, DateRangeSpec, FieldMetricSpec,
    FiltersInput, FiltersResult, FiltersSpec, HistogramBucket, HistogramResult, HistogramSpec,
    MetricAggSpec, MetricResult, NumericRangeEntry, PercentileBucket, PercentilesResult,
    PercentilesSpec, RangeBucket, RangeResult, RangeSpec, SingleBucketResult, TermsAggSpec,
    TermsBucket, TermsResult, TopHitsSpec,
};
use crate::bucket_order::BucketOrder;
use crate::cardinality::{HllPlusPlus, hash_missing, hash64};
use crate::executor::execute_aggs_inner;
use crate::histogram::{
    Step, check_empty_bucket_span, check_field_fls, effective_date_format,
    empty_date_histogram_result, first_date_format, format_epoch_millis_with_format,
    numeric_bucket_index, numeric_bucket_key, outside_hard_bounds, parse_date_bound_ms_with_format,
    parse_offset_ms, resolve_time_zone,
};
use crate::match_source::{MatchSource, matches_or_none};
use crate::metrics::{
    Render, effective_mask_1024, format_metric_value, format_stats_value, kahan_add,
};
use crate::partial::MetricState;
use crate::percentiles::PercentileSketch;
use crate::pipeline::strip_pipeline_sub_aggs;
use crate::range_agg::{default_numeric_range_key, parse_range_bound_ms};
use crate::terms::{
    CompiledFilterPair, effective_final_min_doc_count, has_sub_agg_order, sort_terms_buckets,
};
use crate::top_hits::{TopHitsCollector, rows_of_hits};
use crate::traits::{AggContext, AggMemoryTracker, too_many_buckets_error};
use crate::wrapper_buckets::with_joins_resolved;

/// Hashable wrapper around [`BucketKey`] preserving `-0.0`, `+0.0`, and `NaN` bit patterns.
#[derive(Clone, Debug)]
struct EqBucketKey(BucketKey);

impl PartialEq for EqBucketKey {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (BucketKey::Float(a), BucketKey::Float(b)) => a.to_bits() == b.to_bits(),
            (a, b) => a == b,
        }
    }
}

impl Eq for EqBucketKey {}

impl std::hash::Hash for EqBucketKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(&self.0).hash(state);
        match &self.0 {
            BucketKey::String(s) => s.hash(state),
            BucketKey::Integer(v) => v.hash(state),
            BucketKey::Unsigned(v) => v.hash(state),
            // Keep `-0.0`, `+0.0`, and `NaN` bit patterns distinct to match `terms.rs` & OpenSearch.
            BucketKey::Float(f) => f.to_bits().hash(state),
            BucketKey::Bool(b) => b.hash(state),
        }
    }
}

/// Internal error helper matching `QuorixError::Internal`.
#[inline]
fn internal_err(reason: String) -> QuorixError {
    QuorixError::Internal {
        reason,
        caused_by: None,
    }
}

/// Maximum `(rel_doc, parent_ord)` pairs passed to child nodes in one chunk.
const MAX_CHUNK: usize = MICRO_BATCH_DOCS;

// ================================================================================================
// Field Batch Cache
// ================================================================================================

#[derive(Default)]
struct FieldRegistry {
    names: Vec<String>,
    need_raw_dv: Vec<bool>,
    index: HashMap<String, usize>,
}

impl FieldRegistry {
    fn intern(&mut self, field: &str) -> usize {
        if let Some(&id) = self.index.get(field) {
            return id;
        }
        let id = self.names.len();
        self.names.push(field.to_owned());
        self.need_raw_dv.push(false);
        self.index.insert(field.to_owned(), id);
        id
    }

    /// Interns a field that also requires raw `segment.doc_values` (e.g. `top_hits` sorting on
    /// `date_nanos`, where `agg_doc_values` truncates to milliseconds).
    fn intern_raw(&mut self, field: &str) -> usize {
        let id = self.intern(field);
        self.need_raw_dv[id] = true;
        id
    }
}

struct BatchI64 {
    epoch: u64,
    presence: [u64; MICRO_BATCH_WORDS],
    vals: [i64; MICRO_BATCH_DOCS],
}

impl Default for BatchI64 {
    fn default() -> Self {
        Self {
            epoch: 0,
            presence: [0; MICRO_BATCH_WORDS],
            vals: [0; MICRO_BATCH_DOCS],
        }
    }
}

struct BatchF64 {
    epoch: u64,
    presence: [u64; MICRO_BATCH_WORDS],
    vals: [f64; MICRO_BATCH_DOCS],
}

impl Default for BatchF64 {
    fn default() -> Self {
        Self {
            epoch: 0,
            presence: [0; MICRO_BATCH_WORDS],
            vals: [0.0; MICRO_BATCH_DOCS],
        }
    }
}

struct BatchU64 {
    epoch: u64,
    presence: [u64; MICRO_BATCH_WORDS],
    vals: [u64; MICRO_BATCH_DOCS],
}

impl Default for BatchU64 {
    fn default() -> Self {
        Self {
            epoch: 0,
            presence: [0; MICRO_BATCH_WORDS],
            vals: [0; MICRO_BATCH_DOCS],
        }
    }
}

struct BatchBool {
    epoch: u64,
    presence: [u64; MICRO_BATCH_WORDS],
    vals: [bool; MICRO_BATCH_DOCS],
}

impl Default for BatchBool {
    fn default() -> Self {
        Self {
            epoch: 0,
            presence: [0; MICRO_BATCH_WORDS],
            vals: [false; MICRO_BATCH_DOCS],
        }
    }
}

struct BatchOrds {
    epoch: u64,
    presence: [u64; MICRO_BATCH_WORDS],
    vals: [u32; MICRO_BATCH_DOCS],
}

impl Default for BatchOrds {
    fn default() -> Self {
        Self {
            epoch: 0,
            presence: [0; MICRO_BATCH_WORDS],
            vals: [0; MICRO_BATCH_DOCS],
        }
    }
}

struct MultiBatch<T> {
    epoch: u64,
    offsets: [u32; MICRO_BATCH_DOCS + 1],
    vals: Vec<T>,
}

impl<T> Default for MultiBatch<T> {
    fn default() -> Self {
        Self {
            epoch: 0,
            offsets: [0; MICRO_BATCH_DOCS + 1],
            vals: Vec::new(),
        }
    }
}

impl<T: Copy> MultiBatch<T> {
    #[inline]
    fn slice(&self, rel: usize) -> &[T] {
        let s = self.offsets[rel] as usize;
        let e = self.offsets[rel + 1] as usize;
        &self.vals[s..e]
    }
}

struct SlotBuffers {
    i64_sv: Option<Box<BatchI64>>,
    u64_sv: Option<Box<BatchU64>>,
    f64_sv: Option<Box<BatchF64>>,
    bool_sv: Option<Box<BatchBool>>,
    ord_sv: Option<Box<BatchOrds>>,
    i64_mv: Option<Box<MultiBatch<i64>>>,
    f64_mv: Option<Box<MultiBatch<f64>>>,
    ord_mv: Option<Box<MultiBatch<u32>>>,
    /// Cached per-segment keyword ordinal -> decoded UTF-8/bytes hash (for `cardinality`).
    ord_hash_cache: HashMap<u32, Option<u64>>,
    /// Cached per-segment keyword ordinal -> interned global key ID (per terms node).
    term_buf: Vec<u8>,
}

impl Default for SlotBuffers {
    fn default() -> Self {
        Self {
            i64_sv: None,
            u64_sv: None,
            f64_sv: None,
            bool_sv: None,
            ord_sv: None,
            i64_mv: None,
            f64_mv: None,
            ord_mv: None,
            ord_hash_cache: HashMap::new(),
            term_buf: Vec::new(),
        }
    }
}

impl SlotBuffers {
    fn clear_segment_caches(&mut self) {
        self.ord_hash_cache.clear();
        if let Some(b) = &mut self.i64_sv {
            b.epoch = 0;
        }
        if let Some(b) = &mut self.u64_sv {
            b.epoch = 0;
        }
        if let Some(b) = &mut self.f64_sv {
            b.epoch = 0;
        }
        if let Some(b) = &mut self.bool_sv {
            b.epoch = 0;
        }
        if let Some(b) = &mut self.ord_sv {
            b.epoch = 0;
        }
        if let Some(b) = &mut self.i64_mv {
            b.epoch = 0;
        }
        if let Some(b) = &mut self.f64_mv {
            b.epoch = 0;
        }
        if let Some(b) = &mut self.ord_mv {
            b.epoch = 0;
        }
    }
}

struct SegSlot<'a> {
    dv: Option<ScopedDocValues<'a>>,
    raw_dv: Option<ScopedDocValues<'a>>,
    kind: Option<ColumnKind>,
    multi_valued: bool,
    render: Render,
}

struct FieldView<'a> {
    slots: Vec<SegSlot<'a>>,
    epoch: u64,
    base_doc: u32,
    eff_mask: [u64; MICRO_BATCH_WORDS],
}

impl<'a> FieldView<'a> {
    fn new(reg: &FieldRegistry, segment: &'a dyn SegmentReader, sec: &SecurityContext) -> Self {
        let mut slots = Vec::with_capacity(reg.names.len());
        for (i, name) in reg.names.iter().enumerate() {
            let fid = segment.field_id_by_name(name, sec);
            let dv = fid.and_then(|id| segment.agg_doc_values(id, sec));
            let raw_dv = if reg.need_raw_dv[i] {
                fid.and_then(|id| segment.doc_values(id, sec))
            } else {
                None
            };
            let (kind, multi_valued, render) = match &dv {
                Some(d) => {
                    let k = d.column_kind();
                    let df = (k == ColumnKind::DateMillis)
                        .then(|| fid.and_then(|id| segment.date_format(id, sec)))
                        .flatten();
                    (
                        Some(k),
                        d.is_multi_valued(),
                        Render::for_column(k, df.as_deref()),
                    )
                }
                None => (None, false, Render::Plain),
            };
            slots.push(SegSlot {
                dv,
                raw_dv,
                kind,
                multi_valued,
                render,
            });
        }
        Self {
            slots,
            epoch: 0,
            base_doc: 0,
            eff_mask: [0; MICRO_BATCH_WORDS],
        }
    }

    #[inline]
    fn begin_batch(&mut self, base_doc: u32, eff_mask: [u64; MICRO_BATCH_WORDS]) {
        self.epoch = self.epoch.wrapping_add(1).max(1);
        self.base_doc = base_doc;
        self.eff_mask = eff_mask;
    }

    #[inline]
    fn ensure_i64_sv<'b>(
        &self,
        slot: usize,
        bufs: &'b mut [SlotBuffers],
    ) -> QuorixResult<Option<&'b BatchI64>> {
        let Some(dv) = self.slots[slot].dv.as_ref() else {
            return Ok(None);
        };
        let buf = bufs[slot].i64_sv.get_or_insert_with(Box::default);
        if buf.epoch != self.epoch {
            buf.presence = [0; MICRO_BATCH_WORDS];
            dv.extract_batch_1024_i64(
                self.base_doc,
                &self.eff_mask,
                &mut buf.presence,
                &mut buf.vals,
            )
            .map_err(|e| internal_err(format!("doc values i64 batch failed: {e}")))?;
            buf.epoch = self.epoch;
        }
        Ok(Some(buf))
    }

    #[inline]
    fn ensure_u64_sv<'b>(
        &self,
        slot: usize,
        bufs: &'b mut [SlotBuffers],
    ) -> QuorixResult<Option<&'b BatchU64>> {
        let Some(dv) = self.slots[slot].dv.as_ref() else {
            return Ok(None);
        };
        let buf = bufs[slot].u64_sv.get_or_insert_with(Box::default);
        if buf.epoch != self.epoch {
            buf.presence = [0; MICRO_BATCH_WORDS];
            dv.extract_batch_1024_u64(
                self.base_doc,
                &self.eff_mask,
                &mut buf.presence,
                &mut buf.vals,
            )
            .map_err(|e| internal_err(format!("doc values u64 batch failed: {e}")))?;
            buf.epoch = self.epoch;
        }
        Ok(Some(buf))
    }

    #[inline]
    fn ensure_f64_sv<'b>(
        &self,
        slot: usize,
        bufs: &'b mut [SlotBuffers],
    ) -> QuorixResult<Option<&'b BatchF64>> {
        let Some(dv) = self.slots[slot].dv.as_ref() else {
            return Ok(None);
        };
        let buf = bufs[slot].f64_sv.get_or_insert_with(Box::default);
        if buf.epoch != self.epoch {
            buf.presence = [0; MICRO_BATCH_WORDS];
            dv.extract_batch_1024_f64(
                self.base_doc,
                &self.eff_mask,
                &mut buf.presence,
                &mut buf.vals,
            )
            .map_err(|e| internal_err(format!("doc values f64 batch failed: {e}")))?;
            buf.epoch = self.epoch;
        }
        Ok(Some(buf))
    }

    #[inline]
    fn ensure_bool_sv<'b>(
        &self,
        slot: usize,
        bufs: &'b mut [SlotBuffers],
    ) -> QuorixResult<Option<&'b BatchBool>> {
        let Some(dv) = self.slots[slot].dv.as_ref() else {
            return Ok(None);
        };
        let buf = bufs[slot].bool_sv.get_or_insert_with(Box::default);
        if buf.epoch != self.epoch {
            buf.presence = [0; MICRO_BATCH_WORDS];
            dv.extract_batch_1024_bool(
                self.base_doc,
                &self.eff_mask,
                &mut buf.presence,
                &mut buf.vals,
            )
            .map_err(|e| internal_err(format!("doc values bool batch failed: {e}")))?;
            buf.epoch = self.epoch;
        }
        Ok(Some(buf))
    }

    #[inline]
    fn ensure_ord_sv<'b>(
        &self,
        slot: usize,
        bufs: &'b mut [SlotBuffers],
    ) -> QuorixResult<Option<&'b BatchOrds>> {
        let Some(dv) = self.slots[slot].dv.as_ref() else {
            return Ok(None);
        };
        let buf = bufs[slot].ord_sv.get_or_insert_with(Box::default);
        if buf.epoch != self.epoch {
            buf.presence = [0; MICRO_BATCH_WORDS];
            dv.extract_ordinals_batch_1024(
                self.base_doc,
                &self.eff_mask,
                &mut buf.presence,
                &mut buf.vals,
            )
            .map_err(|e| internal_err(format!("doc values ordinal batch failed: {e}")))?;
            buf.epoch = self.epoch;
        }
        Ok(Some(buf))
    }

    fn ensure_i64_mv<'b>(
        &self,
        slot: usize,
        bufs: &'b mut [SlotBuffers],
    ) -> QuorixResult<Option<&'b MultiBatch<i64>>> {
        let Some(dv) = self.slots[slot].dv.as_ref() else {
            return Ok(None);
        };
        let buf = bufs[slot].i64_mv.get_or_insert_with(Box::default);
        if buf.epoch != self.epoch {
            buf.vals.clear();
            buf.offsets.fill(0);
            let base = self.base_doc;
            let mut cur_rel: usize = 0;
            match self.slots[slot].kind {
                Some(ColumnKind::NumericI64 | ColumnKind::DateMillis) => {
                    dv.for_each_batch_1024_i64(base, &self.eff_mask, |doc_id, vals| {
                        let rel = (doc_id - base) as usize;
                        while cur_rel < rel {
                            buf.offsets[cur_rel + 1] = buf.vals.len() as u32;
                            cur_rel += 1;
                        }
                        buf.vals.extend_from_slice(vals);
                        buf.offsets[rel + 1] = buf.vals.len() as u32;
                        cur_rel = rel + 1;
                    })
                    .map_err(|e| internal_err(format!("doc values mv i64 failed: {e}")))?;
                }
                Some(ColumnKind::NumericU64) => {
                    dv.for_each_batch_1024_u64(base, &self.eff_mask, |doc_id, vals| {
                        let rel = (doc_id - base) as usize;
                        while cur_rel < rel {
                            buf.offsets[cur_rel + 1] = buf.vals.len() as u32;
                            cur_rel += 1;
                        }
                        for &v in vals {
                            buf.vals.push(v as i64);
                        }
                        buf.offsets[rel + 1] = buf.vals.len() as u32;
                        cur_rel = rel + 1;
                    })
                    .map_err(|e| internal_err(format!("doc values mv u64 failed: {e}")))?;
                }
                Some(ColumnKind::NumericF64) => {
                    dv.for_each_batch_1024_f64(base, &self.eff_mask, |doc_id, vals| {
                        let rel = (doc_id - base) as usize;
                        while cur_rel < rel {
                            buf.offsets[cur_rel + 1] = buf.vals.len() as u32;
                            cur_rel += 1;
                        }
                        for &v in vals {
                            buf.vals.push(v as i64);
                        }
                        buf.offsets[rel + 1] = buf.vals.len() as u32;
                        cur_rel = rel + 1;
                    })
                    .map_err(|e| internal_err(format!("doc values mv f64 failed: {e}")))?;
                }
                Some(ColumnKind::Boolean) => {
                    dv.for_each_batch_1024_bool(base, &self.eff_mask, |doc_id, vals| {
                        let rel = (doc_id - base) as usize;
                        while cur_rel < rel {
                            buf.offsets[cur_rel + 1] = buf.vals.len() as u32;
                            cur_rel += 1;
                        }
                        for &v in vals {
                            buf.vals.push(i64::from(v));
                        }
                        buf.offsets[rel + 1] = buf.vals.len() as u32;
                        cur_rel = rel + 1;
                    })
                    .map_err(|e| internal_err(format!("doc values mv bool failed: {e}")))?;
                }
                _ => {}
            }
            let end_len = buf.vals.len() as u32;
            while cur_rel < MICRO_BATCH_DOCS {
                buf.offsets[cur_rel + 1] = end_len;
                cur_rel += 1;
            }
            buf.epoch = self.epoch;
        }
        Ok(Some(buf))
    }

    fn ensure_f64_mv<'b>(
        &self,
        slot: usize,
        bufs: &'b mut [SlotBuffers],
    ) -> QuorixResult<Option<&'b MultiBatch<f64>>> {
        let Some(dv) = self.slots[slot].dv.as_ref() else {
            return Ok(None);
        };
        let buf = bufs[slot].f64_mv.get_or_insert_with(Box::default);
        if buf.epoch != self.epoch {
            buf.vals.clear();
            buf.offsets.fill(0);
            let base = self.base_doc;
            let mut cur_rel: usize = 0;
            match self.slots[slot].kind {
                Some(ColumnKind::NumericF64) => {
                    dv.for_each_batch_1024_f64(base, &self.eff_mask, |doc_id, vals| {
                        let rel = (doc_id - base) as usize;
                        while cur_rel < rel {
                            buf.offsets[cur_rel + 1] = buf.vals.len() as u32;
                            cur_rel += 1;
                        }
                        buf.vals.extend_from_slice(vals);
                        buf.offsets[rel + 1] = buf.vals.len() as u32;
                        cur_rel = rel + 1;
                    })
                    .map_err(|e| internal_err(format!("doc values mv f64 failed: {e}")))?;
                }
                Some(ColumnKind::NumericI64 | ColumnKind::DateMillis) => {
                    dv.for_each_batch_1024_i64(base, &self.eff_mask, |doc_id, vals| {
                        let rel = (doc_id - base) as usize;
                        while cur_rel < rel {
                            buf.offsets[cur_rel + 1] = buf.vals.len() as u32;
                            cur_rel += 1;
                        }
                        for &v in vals {
                            buf.vals.push(v as f64);
                        }
                        buf.offsets[rel + 1] = buf.vals.len() as u32;
                        cur_rel = rel + 1;
                    })
                    .map_err(|e| internal_err(format!("doc values mv i64->f64 failed: {e}")))?;
                }
                Some(ColumnKind::NumericU64) => {
                    dv.for_each_batch_1024_u64(base, &self.eff_mask, |doc_id, vals| {
                        let rel = (doc_id - base) as usize;
                        while cur_rel < rel {
                            buf.offsets[cur_rel + 1] = buf.vals.len() as u32;
                            cur_rel += 1;
                        }
                        for &v in vals {
                            buf.vals.push(v as f64);
                        }
                        buf.offsets[rel + 1] = buf.vals.len() as u32;
                        cur_rel = rel + 1;
                    })
                    .map_err(|e| internal_err(format!("doc values mv u64->f64 failed: {e}")))?;
                }
                Some(ColumnKind::Boolean) => {
                    dv.for_each_batch_1024_bool(base, &self.eff_mask, |doc_id, vals| {
                        let rel = (doc_id - base) as usize;
                        while cur_rel < rel {
                            buf.offsets[cur_rel + 1] = buf.vals.len() as u32;
                            cur_rel += 1;
                        }
                        for &v in vals {
                            buf.vals.push(if v { 1.0 } else { 0.0 });
                        }
                        buf.offsets[rel + 1] = buf.vals.len() as u32;
                        cur_rel = rel + 1;
                    })
                    .map_err(|e| internal_err(format!("doc values mv bool->f64 failed: {e}")))?;
                }
                _ => {}
            }
            let end_len = buf.vals.len() as u32;
            while cur_rel < MICRO_BATCH_DOCS {
                buf.offsets[cur_rel + 1] = end_len;
                cur_rel += 1;
            }
            buf.epoch = self.epoch;
        }
        Ok(Some(buf))
    }

    fn ensure_ord_mv<'b>(
        &self,
        slot: usize,
        bufs: &'b mut [SlotBuffers],
    ) -> QuorixResult<Option<&'b MultiBatch<u32>>> {
        let Some(dv) = self.slots[slot].dv.as_ref() else {
            return Ok(None);
        };
        let buf = bufs[slot].ord_mv.get_or_insert_with(Box::default);
        if buf.epoch != self.epoch {
            buf.vals.clear();
            buf.offsets.fill(0);
            let base = self.base_doc;
            let mut cur_rel: usize = 0;
            dv.for_each_batch_1024_ordinals(base, &self.eff_mask, |doc_id, ord| {
                let rel = (doc_id - base) as usize;
                while cur_rel < rel {
                    buf.offsets[cur_rel + 1] = buf.vals.len() as u32;
                    cur_rel += 1;
                }
                buf.vals.push(ord);
                buf.offsets[rel + 1] = buf.vals.len() as u32;
                cur_rel = rel + 1;
            })
            .map_err(|e| internal_err(format!("doc values mv ord failed: {e}")))?;
            let end_len = buf.vals.len() as u32;
            while cur_rel < MICRO_BATCH_DOCS {
                buf.offsets[cur_rel + 1] = end_len;
                cur_rel += 1;
            }
            buf.epoch = self.epoch;
        }
        Ok(Some(buf))
    }

    #[inline]
    fn ord_hash(
        &self,
        slot: usize,
        ord: u32,
        bufs: &mut [SlotBuffers],
    ) -> QuorixResult<Option<u64>> {
        let Some(dv) = self.slots[slot].dv.as_ref() else {
            return Ok(None);
        };
        if let Some(&cached) = bufs[slot].ord_hash_cache.get(&ord) {
            return Ok(cached);
        }
        let sb = &mut bufs[slot];
        sb.term_buf.clear();
        let h = if dv
            .decode_ord_into(ord, &mut sb.term_buf)
            .map_err(|e| internal_err(format!("decode ord failed: {e}")))?
        {
            Some(hash64(&sb.term_buf))
        } else {
            None
        };
        sb.ord_hash_cache.insert(ord, h);
        Ok(h)
    }
}

/// Returns `true` if `doc_id` is set in `bits`.
#[inline]
fn bit_is_set(bits: &FixedBitset, doc_id: u32) -> bool {
    let w = (doc_id as usize) >> 6;
    bits.as_words()
        .get(w)
        .is_some_and(|&word| (word & (1_u64 << (doc_id & 63))) != 0)
}

#[inline]
fn present(presence: &[u64; MICRO_BATCH_WORDS], rel: usize) -> bool {
    (presence[rel >> 6] & (1_u64 << (rel & 63))) != 0
}

// ================================================================================================
// Lazy Percentile State
// ================================================================================================

struct LazyPctState {
    spec: PercentilesSpec,
    sketch: PercentileSketch,
    shards: Vec<PercentileSketch>,
    last_owner: Option<usize>,
    last_reserved: u64,
}

impl LazyPctState {
    fn new(spec: PercentilesSpec, owner: usize) -> Self {
        Self {
            sketch: PercentileSketch::from_method(spec.method),
            spec,
            shards: Vec::new(),
            last_owner: Some(owner),
            last_reserved: 0,
        }
    }

    #[inline]
    fn ensure_owner(&mut self, owner: usize) {
        if self.last_owner.is_some_and(|o| o != owner) && !self.sketch.is_empty() {
            let fresh = PercentileSketch::from_method(self.spec.method);
            self.shards.push(std::mem::replace(&mut self.sketch, fresh));
            self.last_reserved = 0;
        }
        self.last_owner = Some(owner);
    }

    #[inline]
    fn reserve_extra(
        &mut self,
        extra: u64,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<()> {
        let cur = self.sketch.estimated_bytes();
        let need = cur.saturating_add(extra);
        if need > self.last_reserved {
            tracker.reserve(need - self.last_reserved)?;
            self.last_reserved = need;
        }
        Ok(())
    }

    fn account_growth(&mut self, tracker: &mut AggMemoryTracker<'_>) -> QuorixResult<()> {
        self.reserve_extra(0, tracker)
    }

    fn all_sketches(&self) -> impl Iterator<Item = &PercentileSketch> {
        self.shards.iter().chain(std::iter::once(&self.sketch))
    }

    fn finalize_result(&self, render: &Render) -> (MetricResult, MetricState) {
        let reduced = PercentileSketch::reduced_shards(&self.shards, &self.sketch);
        let mut r = reduced;
        let state = MetricState::of_sketches(self.all_sketches());
        let values = self
            .spec
            .percents
            .iter()
            .map(|&p| (p, r.quantile(p)))
            .collect::<Vec<_>>();
        let result = if self.spec.keyed {
            let mut map = BTreeMap::new();
            let mut as_strings = BTreeMap::new();
            for (p, v) in values {
                let k = crate::ast::format_percentile_key(p);
                if let Some(s) = format_metric_value(v, None, render) {
                    as_strings.insert(k.clone(), s);
                }
                map.insert(k, v);
            }
            MetricResult::Percentiles(PercentilesResult::Keyed {
                values: map,
                as_strings,
            })
        } else {
            MetricResult::Percentiles(PercentilesResult::Unkeyed {
                values: values
                    .into_iter()
                    .map(|(key, value)| PercentileBucket {
                        key,
                        value,
                        value_as_string: format_metric_value(value, None, render),
                    })
                    .collect(),
            })
        };
        (result, state)
    }
}

// ================================================================================================
// Dedup Helper (per document, per (parent_ord, bucket_ord))
// ================================================================================================

#[derive(Default)]
struct DocOrdDedup {
    doc: Option<u32>,
    seen: Vec<(u32, u32)>,
}

impl DocOrdDedup {
    #[inline]
    fn first_time(&mut self, doc: u32, parent_ord: u32, bucket_ord: u32) -> bool {
        if self.doc != Some(doc) {
            self.doc = Some(doc);
            self.seen.clear();
            self.seen.push((parent_ord, bucket_ord));
            return true;
        }
        let pair = (parent_ord, bucket_ord);
        if self.seen.contains(&pair) {
            return false;
        }
        self.seen.push(pair);
        true
    }

    #[inline]
    fn reset_batch(&mut self) {
        self.doc = None;
        self.seen.clear();
    }
}

// ================================================================================================
// Node States
// ================================================================================================

#[derive(Clone)]
struct CompiledDateRangeEntry {
    key: String,
    from: Option<i64>,
    from_as_string: Option<String>,
    to: Option<i64>,
    to_as_string: Option<String>,
}

#[allow(clippy::large_enum_variant)]
enum NodeState {
    Avg {
        name: String,
        spec: FieldMetricSpec,
        slot: usize,
        render: Render,
        sums: Vec<f64>,
        deltas: Vec<f64>,
        counts: Vec<u64>,
    },
    Sum {
        name: String,
        spec: FieldMetricSpec,
        slot: usize,
        render: Render,
        sums: Vec<f64>,
        deltas: Vec<f64>,
    },
    Min {
        name: String,
        spec: FieldMetricSpec,
        slot: usize,
        render: Render,
        mins: Vec<f64>,
        counts: Vec<u64>,
    },
    Max {
        name: String,
        spec: FieldMetricSpec,
        slot: usize,
        render: Render,
        maxs: Vec<f64>,
        counts: Vec<u64>,
    },
    ValueCount {
        name: String,
        slot: usize,
        counts: Vec<u64>,
    },
    Stats {
        name: String,
        spec: FieldMetricSpec,
        slot: usize,
        render: Render,
        sums: Vec<f64>,
        deltas: Vec<f64>,
        mins: Vec<f64>,
        maxs: Vec<f64>,
        counts: Vec<u64>,
    },
    Cardinality {
        name: String,
        spec: CardinalitySpec,
        slot: usize,
        hlls: HashMap<u32, Box<HllPlusPlus>>,
        last_reserved: HashMap<u32, u64>,
    },
    Percentiles {
        name: String,
        spec: PercentilesSpec,
        slot: usize,
        render: Render,
        sketches: HashMap<u32, Box<LazyPctState>>,
    },
    TopHits {
        name: String,
        spec: TopHitsSpec,
        collectors: HashMap<u32, Box<TopHitsCollector>>,
        sorts: Vec<crate::ast::TopSortSpec>,
        /// Segment-cached `ScopedDocValues` slots indexed by sort field position.
        sort_field_slots: Vec<Option<usize>>,
        scratch: Vec<u8>,
    },
    Fallback {
        sub_aggs: AggTree,
        docs: HashMap<u32, Vec<Vec<u32>>>,
        seg_count: usize,
    },
    DateHistogram {
        name: String,
        spec: DateHistogramSpec,
        slot: usize,
        tz: TimeZone,
        offset_ms: i64,
        fmt: Option<String>,
        missing_ms: Option<i64>,
        hard_bounds_ms: Option<(i64, i64)>,
        ext_bounds_ms: Option<(i64, i64)>,
        fixed_utc_ms: Option<i64>,
        step: Option<Step>,
        order: BucketOrder,
        /// `(parent_ord, key_ms)` -> compact `child_ord`.
        ord_map: HashMap<(u32, i64), u32>,
        /// 256-slot direct-mapped lookup cache for hot keys (zero hashing on hit).
        dm_cache: Box<[(u32, i64, u32); 256]>,
        /// Unused on `DateHistogram` (kept for signature parity); `search.max_buckets` is enforced
        /// during `min_doc_count: 0` zero-fill in `finalize_node`, matching `histogram.rs`.
        per_parent_count: HashMap<u32, u64>,
        children_by_parent: HashMap<u32, Vec<(i64, u32)>>,
        doc_counts: Vec<u64>,
        dedup: DocOrdDedup,
        out_rels: Vec<u16>,
        out_ords: Vec<u32>,
        children: Vec<NodeState>,
    },
    Histogram {
        name: String,
        spec: HistogramSpec,
        slot: usize,
        interval: f64,
        offset: f64,
        date_keys: bool,
        bool_keys: bool,
        order: BucketOrder,
        /// `(parent_ord, bucket_idx)` -> compact `child_ord`.
        ord_map: HashMap<(u32, i64), u32>,
        dm_cache: Box<[(u32, i64, u32); 256]>,
        per_parent_count: HashMap<u32, u64>,
        children_by_parent: HashMap<u32, Vec<(i64, u32)>>,
        doc_counts: Vec<u64>,
        dedup: DocOrdDedup,
        out_rels: Vec<u16>,
        out_ords: Vec<u32>,
        children: Vec<NodeState>,
    },
    Range {
        name: String,
        spec: RangeSpec,
        slot: usize,
        sorted_ranges: Vec<NumericRangeEntry>,
        match_bounds: Vec<(Option<f64>, Option<f64>)>,
        ord_map: HashMap<(u32, usize), u32>,
        doc_counts: Vec<u64>,
        dedup: DocOrdDedup,
        children: Vec<NodeState>,
    },
    DateRange {
        name: String,
        spec: DateRangeSpec,
        slot: usize,
        compiled: Vec<CompiledDateRangeEntry>,
        missing_ms: Option<i64>,
        ord_map: HashMap<(u32, usize), u32>,
        doc_counts: Vec<u64>,
        dedup: DocOrdDedup,
        children: Vec<NodeState>,
    },
    Filters {
        name: String,
        spec: FiltersSpec,
        keys: Vec<Option<String>>,
        /// Pre-evaluated per-segment query bitsets (indexed by `seg_idx`, then `filter_idx`).
        seg_bitsets: Vec<Vec<Arc<FixedBitset>>>,
        ord_map: HashMap<(u32, usize), u32>,
        doc_counts: Vec<u64>,
        children: Vec<NodeState>,
    },
    Terms {
        name: String,
        spec: TermsAggSpec,
        slot: usize,
        col_kind: Option<ColumnKind>,
        date_format: Option<String>,
        filters: CompiledFilterPair,
        allow_zero: bool,
        min_doc_count: u64,
        value_type: Option<String>,
        /// Global interned keys (`key_id -> BucketKey`).
        interned_keys: Vec<BucketKey>,
        key_to_id: HashMap<EqBucketKey, u32>,
        /// Per-segment cached `seg_ord -> Option<key_id>` (`None` = rejected by include/exclude).
        seg_ord_map: HashMap<u32, Option<u32>>,
        seg_ord_dense: Option<Vec<u32>>, // u32::MAX = unset, u32::MAX - 1 = rejected
        /// `(parent_ord, key_id)` -> compact `child_ord`.
        ord_map: HashMap<(u32, u32), u32>,
        dm_cache: Box<[(u32, u32, u32); 256]>,
        per_parent_count: HashMap<u32, u64>,
        children_by_parent: HashMap<u32, Vec<(u32, u32)>>,
        doc_counts: Vec<u64>,
        dedup: DocOrdDedup,
        /// Dense flat `(parent_ord, key_id) -> child_ord` cache when small (`<= 65_536` entries)
        /// to eliminate `dm_cache` thrashing and hash lookups on `parents × terms` hot paths.
        dense_ords: Vec<u32>,
        dense_stride: usize,
        out_rels: Vec<u16>,
        out_ords: Vec<u32>,
        /// Pre-selected exact winners for top-level `terms` whose order does not depend on a
        /// sub-aggregation (avoids allocating child state for losing buckets).
        preselected: Option<(TermsResult, HashSet<EqBucketKey>, HashSet<Vec<u8>>)>,
        children: Vec<NodeState>,
    },
}

const DENSE_PAIR_LIMIT: usize = 65_536;
const DENSE_MAX_PARENTS: usize = 64;
const DENSE_MAX_KEYS: usize = 2_048;

const UNSET_KEY: u32 = u32::MAX;
const REJECTED_KEY: u32 = u32::MAX - 1;
const DENSE_ORD_CACHE_LIMIT: usize = 262_144;

impl NodeState {
    fn reset_segment_caches(&mut self) {
        match self {
            Self::Terms {
                seg_ord_map,
                seg_ord_dense,
                children,
                ..
            } => {
                seg_ord_map.clear();
                *seg_ord_dense = None;
                for c in children {
                    c.reset_segment_caches();
                }
            }
            Self::DateHistogram { children, .. }
            | Self::Histogram { children, .. }
            | Self::Range { children, .. }
            | Self::DateRange { children, .. }
            | Self::Filters { children, .. } => {
                for c in children {
                    c.reset_segment_caches();
                }
            }
            _ => {}
        }
    }
}

#[inline]
fn grow_f64(
    v: &mut Vec<f64>,
    ord: usize,
    init: f64,
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<()> {
    if ord >= v.len() {
        let new_len = (ord + 1).max(v.len().saturating_mul(2).max(16));
        let delta = ((new_len - v.len()) * core::mem::size_of::<f64>()) as u64;
        tracker.reserve(delta)?;
        v.resize(new_len, init);
    }
    Ok(())
}

#[inline]
fn grow_u64(v: &mut Vec<u64>, ord: usize, tracker: &mut AggMemoryTracker<'_>) -> QuorixResult<()> {
    if ord >= v.len() {
        let new_len = (ord + 1).max(v.len().saturating_mul(2).max(16));
        let delta = ((new_len - v.len()) * core::mem::size_of::<u64>()) as u64;
        tracker.reserve(delta)?;
        v.resize(new_len, 0);
    }
    Ok(())
}

// ================================================================================================
// Eligibility & Planning
// ================================================================================================

fn is_range_field_any(
    segments: &[Arc<dyn SegmentReader>],
    field: &str,
    sec: &SecurityContext,
) -> bool {
    segments
        .iter()
        .any(|s| crate::range_values::range_kind(s.as_ref(), field, sec).is_some())
}

fn has_masked_field_any(
    segments: &[Arc<dyn SegmentReader>],
    field: &str,
    sec: &SecurityContext,
) -> bool {
    segments.iter().any(|s| {
        s.field_id_by_name(field, sec)
            .and_then(|fid| s.agg_doc_values(fid, sec))
            .is_some_and(|dv| dv.is_masked())
    })
}

fn primary_col_kind(
    segments: &[Arc<dyn SegmentReader>],
    field: &str,
    sec: &SecurityContext,
) -> Option<ColumnKind> {
    segments.iter().find_map(|s| {
        let fid = s.field_id_by_name(field, sec)?;
        s.agg_doc_values(fid, sec).map(|dv| dv.column_kind())
    })
}

fn owners_all_same(segments: &[Arc<dyn SegmentReader>], ctx: AggContext<'_>) -> bool {
    if segments.len() <= 1 {
        return true;
    }
    let first = ctx.owner(0);
    (1..segments.len()).all(|i| ctx.owner(i) == first)
}

fn try_plan_leaf(
    name: &str,
    spec: &AggSpec,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    reg: &mut FieldRegistry,
) -> QuorixResult<Option<NodeState>> {
    if !spec.value_sources.is_empty() || !spec.sub_aggs.is_empty() {
        return Ok(None);
    }
    let AggKind::Metric(metric) = &spec.kind else {
        return Ok(None);
    };
    // Finding #6: validate every nested leaf using the reference checks.
    crate::term_filters::require_number_or_date_field(&spec.kind, segments, sec)?;
    crate::term_filters::reject_range_field_for(&spec.kind, segments, sec)?;
    if ctx.partial().is_none() {
        crate::term_filters::require_sort_fields_mapped(&spec.kind, segments)?;
    }
    // Check numeric-only metric aggregations against string/keyword columns eagerly (same message
    // as `metrics.rs:1422`), even when a bucket ends up empty.
    if let Some((agg_name, field)) = match metric {
        MetricAggSpec::Avg(s) if s.script.is_none() => Some(("avg", s.field.as_str())),
        MetricAggSpec::Sum(s) if s.script.is_none() => Some(("sum", s.field.as_str())),
        MetricAggSpec::Min(s) if s.script.is_none() => Some(("min", s.field.as_str())),
        MetricAggSpec::Max(s) if s.script.is_none() => Some(("max", s.field.as_str())),
        MetricAggSpec::Stats(s) if s.script.is_none() => Some(("stats", s.field.as_str())),
        _ => None,
    } && let Some(info) = segments.iter().find_map(|s| {
        let fid = s.field_id_by_name(field, sec)?;
        s.field_info(fid, sec)
    }) && matches!(
        info.field_type.as_str(),
        "keyword" | "text" | "wildcard" | "constant_keyword"
    ) {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Field [{field}] of type [{}] is not supported for aggregation [{agg_name}]",
                info.field_type
            ),
        });
    }
    let node = match metric {
        MetricAggSpec::Avg(s) if s.script.is_none() => {
            if is_range_field_any(segments, &s.field, sec) {
                return Ok(None);
            }
            Some(NodeState::Avg {
                name: name.to_owned(),
                spec: s.clone(),
                slot: reg.intern(&s.field),
                render: Render::Plain,
                sums: Vec::new(),
                deltas: Vec::new(),
                counts: Vec::new(),
            })
        }
        MetricAggSpec::Sum(s) if s.script.is_none() => {
            if is_range_field_any(segments, &s.field, sec) {
                return Ok(None);
            }
            Some(NodeState::Sum {
                name: name.to_owned(),
                spec: s.clone(),
                slot: reg.intern(&s.field),
                render: Render::Plain,
                sums: Vec::new(),
                deltas: Vec::new(),
            })
        }
        MetricAggSpec::Min(s) if s.script.is_none() => {
            if is_range_field_any(segments, &s.field, sec) {
                return Ok(None);
            }
            Some(NodeState::Min {
                name: name.to_owned(),
                spec: s.clone(),
                slot: reg.intern(&s.field),
                render: Render::Plain,
                mins: Vec::new(),
                counts: Vec::new(),
            })
        }
        MetricAggSpec::Max(s) if s.script.is_none() => {
            if is_range_field_any(segments, &s.field, sec) {
                return Ok(None);
            }
            Some(NodeState::Max {
                name: name.to_owned(),
                spec: s.clone(),
                slot: reg.intern(&s.field),
                render: Render::Plain,
                maxs: Vec::new(),
                counts: Vec::new(),
            })
        }
        MetricAggSpec::ValueCount(s) if s.script.is_none() => {
            if is_range_field_any(segments, &s.field, sec) {
                return Ok(None);
            }
            Some(NodeState::ValueCount {
                name: name.to_owned(),
                slot: reg.intern(&s.field),
                counts: Vec::new(),
            })
        }
        MetricAggSpec::Stats(s) if s.script.is_none() => {
            if is_range_field_any(segments, &s.field, sec) {
                return Ok(None);
            }
            Some(NodeState::Stats {
                name: name.to_owned(),
                spec: s.clone(),
                slot: reg.intern(&s.field),
                render: Render::Plain,
                sums: Vec::new(),
                deltas: Vec::new(),
                mins: Vec::new(),
                maxs: Vec::new(),
                counts: Vec::new(),
            })
        }
        MetricAggSpec::Cardinality(s) if s.script.is_none() => {
            if is_range_field_any(segments, &s.field, sec) {
                return Ok(None);
            }
            Some(NodeState::Cardinality {
                name: name.to_owned(),
                spec: s.clone(),
                slot: reg.intern(&s.field),
                hlls: HashMap::new(),
                last_reserved: HashMap::new(),
            })
        }
        MetricAggSpec::Percentiles(s) => {
            if is_range_field_any(segments, &s.field, sec) {
                return Ok(None);
            }
            Some(NodeState::Percentiles {
                name: name.to_owned(),
                spec: s.clone(),
                slot: reg.intern(&s.field),
                render: Render::Plain,
                sketches: HashMap::new(),
            })
        }
        MetricAggSpec::TopHits(s) => {
            if s.from.saturating_add(s.size) == 0 {
                return Ok(None);
            }
            let sorts = if s.sort.is_empty() {
                vec![crate::ast::TopSortSpec::new(
                    "_score",
                    crate::ast::TopSortOrder::Desc,
                )]
            } else {
                s.sort.clone()
            };
            let sort_field_slots = sorts
                .iter()
                .map(|so| {
                    if so.field == "_score" || so.field == "_doc" || so.field == "_id" {
                        None
                    } else {
                        Some(reg.intern_raw(&so.field))
                    }
                })
                .collect();
            Some(NodeState::TopHits {
                name: name.to_owned(),
                spec: s.clone(),
                collectors: HashMap::new(),
                sorts,
                sort_field_slots,
                scratch: Vec::with_capacity(32),
            })
        }
        _ => None,
    };
    Ok(node)
}

fn plan_children(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    now_ms: i64,
    reg: &mut FieldRegistry,
    analyzers: &mut Option<AnalyzerRegistry>,
) -> QuorixResult<Vec<NodeState>> {
    let mut children = Vec::new();
    let mut fallback = AggTree::default();
    for (cname, cspec) in tree.iter() {
        if let Some(node) = try_plan_node(cname, cspec, segments, sec, ctx, now_ms, reg, analyzers)?
        {
            children.push(node);
        } else {
            fallback.aggs.insert(cname.clone(), cspec.clone());
        }
    }
    if !fallback.is_empty() {
        children.push(NodeState::Fallback {
            sub_aggs: fallback,
            docs: HashMap::new(),
            seg_count: segments.len(),
        });
    }
    Ok(children)
}

#[allow(clippy::too_many_arguments)]
fn try_plan_node(
    name: &str,
    spec: &AggSpec,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    now_ms: i64,
    reg: &mut FieldRegistry,
    analyzers: &mut Option<AnalyzerRegistry>,
) -> QuorixResult<Option<NodeState>> {
    if !spec.value_sources.is_empty() {
        return Ok(None);
    }
    // Finding #6: validate bucket node fields with the reference checks.
    crate::term_filters::require_number_or_date_field(&spec.kind, segments, sec)?;
    crate::term_filters::reject_range_field_for(&spec.kind, segments, sec)?;
    if ctx.partial().is_none() {
        crate::term_filters::require_sort_fields_mapped(&spec.kind, segments)?;
    }
    if let Some(leaf) = try_plan_leaf(name, spec, segments, sec, ctx, reg)? {
        return Ok(Some(leaf));
    }
    let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
    if sub.is_empty() {
        return Ok(None);
    }
    match &spec.kind {
        AggKind::DateHistogram(dh) => {
            if is_range_field_any(segments, &dh.field, sec) {
                return Ok(None);
            }
            if dh.fixed_interval.is_none() && dh.calendar_interval.is_none() {
                return Ok(None);
            }
            let order = BucketOrder::new(&dh.order, &sub)?;
            let tz = resolve_time_zone(dh.time_zone.as_deref())?;
            let offset_ms = parse_offset_ms(dh.offset.as_deref())?;
            let fmt = effective_date_format(dh.format.as_deref(), &dh.field, segments, sec);
            let missing_ms = dh
                .missing
                .as_ref()
                .map(|b| parse_date_bound_ms_with_format(b, &tz, now_ms, fmt.as_deref()))
                .transpose()?;
            let ext_bounds_ms = dh
                .extended_bounds
                .as_ref()
                .map(|eb| {
                    Ok::<_, QuorixError>((
                        parse_date_bound_ms_with_format(&eb.min, &tz, now_ms, fmt.as_deref())?,
                        if matches!(eb.max, DateBound::Unbounded) {
                            i64::MAX
                        } else {
                            parse_date_bound_ms_with_format(&eb.max, &tz, now_ms, fmt.as_deref())?
                        },
                    ))
                })
                .transpose()?;
            let raw_hard_ms = dh
                .hard_bounds
                .as_ref()
                .map(|hb| {
                    Ok::<_, QuorixError>((
                        parse_date_bound_ms_with_format(&hb.min, &tz, now_ms, fmt.as_deref())?,
                        if matches!(hb.max, DateBound::Unbounded) {
                            i64::MAX
                        } else {
                            parse_date_bound_ms_with_format(&hb.max, &tz, now_ms, fmt.as_deref())?
                        },
                    ))
                })
                .transpose()?;
            let step = dh
                .fixed_interval
                .map(|f| Step::Fixed(f.millis))
                .or_else(|| dh.calendar_interval.map(Step::Calendar));
            let hard_bounds_ms = match (raw_hard_ms, &step) {
                (Some((lo, hi)), Some(st)) => {
                    if let Some((emin, emax)) = ext_bounds_ms {
                        let outside = (emax != i64::MAX
                            && hi != i64::MAX
                            && st.floor(emax, &tz)? > st.floor(hi, &tz)?)
                            || (emin != i64::MIN
                                && lo != i64::MIN
                                && st.floor(emin, &tz)? < st.floor(lo, &tz)?);
                        if outside {
                            return Ok(None); // let old path produce the exact error message
                        }
                    }
                    let first_key_from = |x: i64| -> QuorixResult<i64> {
                        let key = st
                            .floor(x.wrapping_sub(offset_ms), &tz)?
                            .saturating_add(offset_ms);
                        if key >= x {
                            Ok(key)
                        } else {
                            Ok(st
                                .next(key.wrapping_sub(offset_ms), &tz)?
                                .saturating_add(offset_ms))
                        }
                    };
                    let lo = if lo == i64::MIN {
                        lo
                    } else {
                        first_key_from(st.floor(lo, &tz)?)?
                    };
                    let hi = if hi == i64::MAX {
                        hi
                    } else {
                        first_key_from(st.floor(hi, &tz)?)?.saturating_sub(1)
                    };
                    Some((lo, hi))
                }
                (b, _) => b,
            };
            check_field_fls(segments, &dh.field, sec)?;
            let fixed_utc_ms = dh
                .fixed_interval
                .filter(|_| tz == TimeZone::UTC)
                .map(|f| f.millis);
            let slot = reg.intern(&dh.field);
            let children = plan_children(&sub, segments, sec, ctx, now_ms, reg, analyzers)?;
            Ok(Some(NodeState::DateHistogram {
                name: name.to_owned(),
                spec: dh.clone(),
                slot,
                tz,
                offset_ms,
                fmt,
                missing_ms,
                hard_bounds_ms,
                ext_bounds_ms,
                fixed_utc_ms,
                step,
                order,
                ord_map: HashMap::new(),
                dm_cache: Box::new([(u32::MAX, 0, 0); 256]),
                per_parent_count: HashMap::new(),
                children_by_parent: HashMap::new(),
                doc_counts: Vec::new(),
                dedup: DocOrdDedup::default(),
                out_rels: Vec::with_capacity(MICRO_BATCH_DOCS),
                out_ords: Vec::with_capacity(MICRO_BATCH_DOCS),
                children,
            }))
        }
        AggKind::Histogram(h) => {
            if h.interval <= 0.0 || !h.interval.is_finite() {
                return Ok(None);
            }
            if is_range_field_any(segments, &h.field, sec) {
                return Ok(None);
            }
            let order = BucketOrder::new(&h.order, &sub)?;
            check_field_fls(segments, &h.field, sec)?;
            let date_keys = crate::range_values::is_date_field(segments, &h.field, sec);
            let bool_keys = crate::range_values::is_boolean_field(segments, &h.field, sec);
            let slot = reg.intern(&h.field);
            let children = plan_children(&sub, segments, sec, ctx, now_ms, reg, analyzers)?;
            Ok(Some(NodeState::Histogram {
                name: name.to_owned(),
                spec: h.clone(),
                slot,
                interval: h.interval,
                offset: h.offset,
                date_keys,
                bool_keys,
                order,
                ord_map: HashMap::new(),
                dm_cache: Box::new([(u32::MAX, 0, 0); 256]),
                per_parent_count: HashMap::new(),
                children_by_parent: HashMap::new(),
                doc_counts: Vec::new(),
                dedup: DocOrdDedup::default(),
                out_rels: Vec::with_capacity(MICRO_BATCH_DOCS),
                out_ords: Vec::with_capacity(MICRO_BATCH_DOCS),
                children,
            }))
        }
        AggKind::Range(r) => {
            if is_range_field_any(segments, &r.field, sec) {
                return Ok(None);
            }
            let mut sorted_ranges = r.ranges.clone();
            sorted_ranges.sort_by(|x, y| {
                let f = x
                    .from
                    .unwrap_or(f64::NEG_INFINITY)
                    .total_cmp(&y.from.unwrap_or(f64::NEG_INFINITY));
                f.then(
                    x.to.unwrap_or(f64::INFINITY)
                        .total_cmp(&y.to.unwrap_or(f64::INFINITY)),
                )
            });
            let match_bounds = sorted_ranges.iter().map(|e| (e.from, e.to)).collect();
            let slot = reg.intern(&r.field);
            let children = plan_children(&sub, segments, sec, ctx, now_ms, reg, analyzers)?;
            Ok(Some(NodeState::Range {
                name: name.to_owned(),
                spec: r.clone(),
                slot,
                sorted_ranges,
                match_bounds,
                ord_map: HashMap::new(),
                doc_counts: Vec::new(),
                dedup: DocOrdDedup::default(),
                children,
            }))
        }
        AggKind::DateRange(dr) => {
            if is_range_field_any(segments, &dr.field, sec) {
                return Ok(None);
            }
            let tz = resolve_time_zone(dr.time_zone.as_deref())?;
            let date_format = effective_date_format(dr.format.as_deref(), &dr.field, segments, sec);
            let fmt = date_format.as_deref();
            let missing_ms = dr
                .missing
                .as_ref()
                .map(|b| parse_date_bound_ms_with_format(b, &tz, now_ms, fmt))
                .transpose()?;
            let mut compiled = Vec::with_capacity(dr.ranges.len());
            for entry in &dr.ranges {
                let from = entry
                    .from
                    .as_ref()
                    .map(|b| parse_range_bound_ms(b, &tz, now_ms, fmt))
                    .transpose()?;
                let to = entry
                    .to
                    .as_ref()
                    .map(|b| parse_range_bound_ms(b, &tz, now_ms, fmt))
                    .transpose()?;
                let from_as_string =
                    from.map(|ms| format_epoch_millis_with_format(ms, &tz, first_date_format(fmt)));
                let to_as_string =
                    to.map(|ms| format_epoch_millis_with_format(ms, &tz, first_date_format(fmt)));
                let key = entry.key.clone().unwrap_or_else(|| {
                    let f = from_as_string.as_deref().unwrap_or("*");
                    let t = to_as_string.as_deref().unwrap_or("*");
                    format!("{f}-{t}")
                });
                compiled.push(CompiledDateRangeEntry {
                    key,
                    from,
                    from_as_string,
                    to,
                    to_as_string,
                });
            }
            compiled.sort_by_key(|r| (r.from.unwrap_or(i64::MIN), r.to.unwrap_or(i64::MAX)));
            let slot = reg.intern(&dr.field);
            let children = plan_children(&sub, segments, sec, ctx, now_ms, reg, analyzers)?;
            Ok(Some(NodeState::DateRange {
                name: name.to_owned(),
                spec: dr.clone(),
                slot,
                compiled,
                missing_ms,
                ord_map: HashMap::new(),
                doc_counts: Vec::new(),
                dedup: DocOrdDedup::default(),
                children,
            }))
        }
        AggKind::Filters(fs) => {
            let (keys, queries): (Vec<Option<String>>, Vec<Query>) = match &fs.filters {
                FiltersInput::Keyed(map) => (
                    map.keys().map(|k| Some(k.clone())).collect(),
                    map.values().cloned().collect(),
                ),
                FiltersInput::Anonymous(list) => {
                    (list.iter().map(|_| None).collect(), list.clone())
                }
            };
            let opts = QueryExecOptions {
                knn_checked: true,
                ..QueryExecOptions::default()
            };
            let mut seg_bitsets: Vec<Vec<Arc<FixedBitset>>> = (0..segments.len())
                .map(|_| Vec::with_capacity(queries.len()))
                .collect();
            let az = match ctx.analyzers() {
                Some(reg) => reg,
                None => analyzers.get_or_insert_with(AnalyzerRegistry::with_builtins),
            };
            for q in &queries {
                let resolved =
                    with_joins_resolved(q, segments, sec, az, ctx.breaker(), ctx.cancel())?;
                for (seg_idx, segment) in segments.iter().enumerate() {
                    let (bits, _) =
                        execute_query_to_bitset(&resolved, segment.as_ref(), sec, az, opts)?;
                    seg_bitsets[seg_idx].push(bits);
                }
            }
            let children = plan_children(&sub, segments, sec, ctx, now_ms, reg, analyzers)?;
            Ok(Some(NodeState::Filters {
                name: name.to_owned(),
                spec: fs.clone(),
                keys,
                seg_bitsets,
                ord_map: HashMap::new(),
                doc_counts: Vec::new(),
                children,
            }))
        }
        AggKind::Terms(ts) => {
            if ts.script.is_some()
                || ts.field == "_index"
                || !owners_all_same(segments, ctx)
                || is_range_field_any(segments, &ts.field, sec)
                || has_masked_field_any(segments, &ts.field, sec)
                // Zero buckets then list the `missing` value also when no document lacks the
                // field, which only the path below does.
                || (ts.missing.is_some() && ts.min_doc_count == 0)
            {
                return Ok(None);
            }
            // Match old path's constant/unmapped handling and `reject_pattern_on_non_string`.
            let col_kind = primary_col_kind(segments, &ts.field, sec);
            if matches!(col_kind, Some(ColumnKind::SortedKeyword))
                && ts.collect_mode == crate::ast::TermsCollectMode::BreadthFirst
                && !has_sub_agg_order(ts)
            {
                // Keep explicit breadth_first 2-pass semantics on the existing path.
                return Ok(None);
            }
            let Some(kind) = col_kind else {
                return Ok(None);
            };
            crate::term_filters::reject_pattern_on_non_string(
                name,
                &ts.field,
                ts.include.as_ref(),
                ts.exclude.as_ref(),
                segments,
                sec,
            )?;
            let filters = CompiledFilterPair::compile(ts)?;
            let allow_zero = sec.can_use_min_doc_count_zero();
            let min_doc_count = effective_final_min_doc_count(ts, allow_zero);
            let date_format = (kind == ColumnKind::DateMillis)
                .then(|| effective_date_format(None, &ts.field, segments, sec))
                .flatten();
            let value_type = spec
                .value_sources
                .iter()
                .find(|s| s.slot == 0)
                .and_then(|s| s.value_type.clone());
            let slot = reg.intern(&ts.field);
            let children = plan_children(&sub, segments, sec, ctx, now_ms, reg, analyzers)?;
            Ok(Some(NodeState::Terms {
                name: name.to_owned(),
                spec: ts.clone(),
                slot,
                col_kind: Some(kind),
                date_format,
                filters,
                allow_zero,
                min_doc_count,
                value_type,
                interned_keys: Vec::new(),
                key_to_id: HashMap::new(),
                seg_ord_map: HashMap::new(),
                seg_ord_dense: None,
                ord_map: HashMap::new(),
                dm_cache: Box::new([(u32::MAX, u32::MAX, 0); 256]),
                per_parent_count: HashMap::new(),
                children_by_parent: HashMap::new(),
                doc_counts: Vec::new(),
                dedup: DocOrdDedup::default(),
                dense_ords: Vec::new(),
                dense_stride: 0,
                out_rels: Vec::with_capacity(MICRO_BATCH_DOCS),
                out_ords: Vec::with_capacity(MICRO_BATCH_DOCS),
                preselected: None,
                children,
            }))
        }
        _ => Ok(None),
    }
}

// ================================================================================================
// Batch Collection
// ================================================================================================

fn load_single_f64_for_slot(
    view: &FieldView<'_>,
    slot: usize,
    bufs: &mut [SlotBuffers],
) -> QuorixResult<Option<([u64; MICRO_BATCH_WORDS], Option<ColumnKind>)>> {
    let Some(kind) = view.slots[slot].kind else {
        return Ok(None);
    };
    let presence = match kind {
        ColumnKind::NumericF64 => {
            let Some(b) = view.ensure_f64_sv(slot, bufs)? else {
                return Ok(None);
            };
            b.presence
        }
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            let Some(b) = view.ensure_i64_sv(slot, bufs)? else {
                return Ok(None);
            };
            b.presence
        }
        ColumnKind::NumericU64 => {
            let Some(b) = view.ensure_u64_sv(slot, bufs)? else {
                return Ok(None);
            };
            b.presence
        }
        ColumnKind::Boolean => {
            let Some(b) = view.ensure_bool_sv(slot, bufs)? else {
                return Ok(None);
            };
            b.presence
        }
        ColumnKind::SortedKeyword => return Ok(None),
    };
    Ok(Some((presence, Some(kind))))
}

#[inline]
fn read_cached_f64(bufs: &[SlotBuffers], slot: usize, kind: ColumnKind, rel: usize) -> f64 {
    match kind {
        ColumnKind::NumericF64 => bufs[slot].f64_sv.as_deref().expect("loaded").vals[rel],
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            bufs[slot].i64_sv.as_deref().expect("loaded").vals[rel] as f64
        }
        ColumnKind::NumericU64 => bufs[slot].u64_sv.as_deref().expect("loaded").vals[rel] as f64,
        ColumnKind::Boolean => {
            if bufs[slot].bool_sv.as_deref().expect("loaded").vals[rel] {
                1.0
            } else {
                0.0
            }
        }
        ColumnKind::SortedKeyword => unreachable!(),
    }
}

#[inline]
fn read_cached_i64(bufs: &[SlotBuffers], slot: usize, kind: ColumnKind, rel: usize) -> i64 {
    match kind {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            bufs[slot].i64_sv.as_deref().expect("loaded").vals[rel]
        }
        ColumnKind::NumericU64 => bufs[slot].u64_sv.as_deref().expect("loaded").vals[rel] as i64,
        ColumnKind::NumericF64 => bufs[slot].f64_sv.as_deref().expect("loaded").vals[rel] as i64,
        ColumnKind::Boolean => i64::from(bufs[slot].bool_sv.as_deref().expect("loaded").vals[rel]),
        ColumnKind::SortedKeyword => unreachable!(),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn intern_bucket_ord_i64(
    ord_map: &mut HashMap<(u32, i64), u32>,
    dm_cache: &mut [(u32, i64, u32); 256],
    per_parent_count: &mut HashMap<u32, u64>,
    children_by_parent: &mut HashMap<u32, Vec<(i64, u32)>>,
    doc_counts: &mut Vec<u64>,
    parent_ord: u32,
    key: i64,
    max_buckets: u64,
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<u32> {
    let slot = ((parent_ord.wrapping_mul(31)) ^ ((key ^ (key >> 17)) as u32)) as usize & 255;
    let entry = dm_cache[slot];
    if entry.0 == parent_ord && entry.1 == key {
        return Ok(entry.2);
    }
    if let Some(&ord) = ord_map.get(&(parent_ord, key)) {
        dm_cache[slot] = (parent_ord, key, ord);
        return Ok(ord);
    }
    let ord = doc_counts.len() as u32;
    let _ = max_buckets;
    let _ = per_parent_count;
    tracker.reserve(48)?;
    doc_counts.push(0);
    ord_map.insert((parent_ord, key), ord);
    children_by_parent
        .entry(parent_ord)
        .or_default()
        .push((key, ord));
    dm_cache[slot] = (parent_ord, key, ord);
    Ok(ord)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn intern_bucket_ord_u32(
    ord_map: &mut HashMap<(u32, u32), u32>,
    dm_cache: &mut [(u32, u32, u32); 256],
    per_parent_count: &mut HashMap<u32, u64>,
    children_by_parent: &mut HashMap<u32, Vec<(u32, u32)>>,
    doc_counts: &mut Vec<u64>,
    parent_ord: u32,
    key: u32,
    max_buckets: u64,
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<u32> {
    let slot = ((parent_ord.wrapping_mul(17)) ^ key.wrapping_mul(0x9e37)) as usize & 255;
    let entry = dm_cache[slot];
    if entry.0 == parent_ord && entry.1 == key {
        return Ok(entry.2);
    }
    if let Some(&ord) = ord_map.get(&(parent_ord, key)) {
        dm_cache[slot] = (parent_ord, key, ord);
        return Ok(ord);
    }
    let _ = max_buckets;
    let _ = per_parent_count;
    let ord = doc_counts.len() as u32;
    tracker.reserve(44)?;
    doc_counts.push(0);
    ord_map.insert((parent_ord, key), ord);
    children_by_parent
        .entry(parent_ord)
        .or_default()
        .push((key, ord));
    dm_cache[slot] = (parent_ord, key, ord);
    Ok(ord)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn flush_children(
    children: &mut [NodeState],
    seg_idx: usize,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    view: &FieldView<'_>,
    bufs: &mut [SlotBuffers],
    out_rels: &mut Vec<u16>,
    out_ords: &mut Vec<u32>,
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<()> {
    if out_rels.is_empty() {
        return Ok(());
    }
    for (r_chunk, o_chunk) in out_rels.chunks(MAX_CHUNK).zip(out_ords.chunks(MAX_CHUNK)) {
        for child in children.iter_mut() {
            collect_node(
                child, seg_idx, segment, sec, ctx, view, bufs, r_chunk, o_chunk, tracker,
            )?;
        }
    }
    out_rels.clear();
    out_ords.clear();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_node(
    node: &mut NodeState,
    seg_idx: usize,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    view: &FieldView<'_>,
    bufs: &mut [SlotBuffers],
    rels: &[u16],
    parent_ords: &[u32],
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<()> {
    if rels.is_empty() {
        return Ok(());
    }
    let max_buckets = ctx.max_buckets();
    let owner = ctx.owner(seg_idx);
    match node {
        NodeState::Avg {
            slot,
            spec,
            render,
            sums,
            deltas,
            counts,
            ..
        } => {
            render.absorb(&view.slots[*slot].render);
            let missing = spec.missing;
            let mut missing_ords: Vec<u32> = Vec::new();
            if let Some(&max_p) = parent_ords.iter().max() {
                let mp = max_p as usize;
                grow_f64(sums, mp, 0.0, tracker)?;
                grow_f64(deltas, mp, 0.0, tracker)?;
                grow_u64(counts, mp, tracker)?;
            }
            if view.slots[*slot].kind.is_none() {
                if let Some(mv) = missing {
                    for &p in parent_ords {
                        let oi = p as usize;
                        kahan_add(&mut sums[oi], &mut deltas[oi], mv);
                        counts[oi] += 1;
                    }
                }
            } else if !view.slots[*slot].multi_valued {
                if let Some((presence, Some(kind))) = load_single_f64_for_slot(view, *slot, bufs)? {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        let r = rel as usize;
                        if present(&presence, r) {
                            let v = read_cached_f64(bufs, *slot, kind, r);
                            let oi = p as usize;
                            kahan_add(&mut sums[oi], &mut deltas[oi], v);
                            counts[oi] += 1;
                        } else if missing.is_some() {
                            missing_ords.push(p);
                        }
                    }
                }
            } else if let Some(mv_batch) = view.ensure_f64_mv(*slot, bufs)? {
                for (&rel, &p) in rels.iter().zip(parent_ords) {
                    let s = mv_batch.slice(rel as usize);
                    if s.is_empty() {
                        if missing.is_some() {
                            missing_ords.push(p);
                        }
                    } else {
                        let oi = p as usize;
                        for &v in s {
                            kahan_add(&mut sums[oi], &mut deltas[oi], v);
                        }
                        counts[oi] += s.len() as u64;
                    }
                }
            }
            if let Some(mv) = missing {
                for p in missing_ords {
                    let oi = p as usize;
                    kahan_add(&mut sums[oi], &mut deltas[oi], mv);
                    counts[oi] += 1;
                }
            }
        }
        NodeState::Sum {
            slot,
            spec,
            render,
            sums,
            deltas,
            ..
        } => {
            render.absorb(&view.slots[*slot].render);
            let missing = spec.missing;
            let mut missing_ords: Vec<u32> = Vec::new();
            if view.slots[*slot].kind.is_none() {
                if let Some(mv) = missing {
                    for &p in parent_ords {
                        let oi = p as usize;
                        grow_f64(sums, oi, 0.0, tracker)?;
                        grow_f64(deltas, oi, 0.0, tracker)?;
                        kahan_add(&mut sums[oi], &mut deltas[oi], mv);
                    }
                }
            } else if !view.slots[*slot].multi_valued {
                if let Some((presence, Some(kind))) = load_single_f64_for_slot(view, *slot, bufs)? {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        let r = rel as usize;
                        if present(&presence, r) {
                            let v = read_cached_f64(bufs, *slot, kind, r);
                            let oi = p as usize;
                            grow_f64(sums, oi, 0.0, tracker)?;
                            grow_f64(deltas, oi, 0.0, tracker)?;
                            kahan_add(&mut sums[oi], &mut deltas[oi], v);
                        } else if missing.is_some() {
                            missing_ords.push(p);
                        }
                    }
                }
            } else if let Some(mv_batch) = view.ensure_f64_mv(*slot, bufs)? {
                for (&rel, &p) in rels.iter().zip(parent_ords) {
                    let s = mv_batch.slice(rel as usize);
                    if s.is_empty() {
                        if missing.is_some() {
                            missing_ords.push(p);
                        }
                    } else {
                        let oi = p as usize;
                        grow_f64(sums, oi, 0.0, tracker)?;
                        grow_f64(deltas, oi, 0.0, tracker)?;
                        for &v in s {
                            kahan_add(&mut sums[oi], &mut deltas[oi], v);
                        }
                    }
                }
            }
            if let Some(mv) = missing {
                for p in missing_ords {
                    let oi = p as usize;
                    grow_f64(sums, oi, 0.0, tracker)?;
                    grow_f64(deltas, oi, 0.0, tracker)?;
                    kahan_add(&mut sums[oi], &mut deltas[oi], mv);
                }
            }
        }
        NodeState::Min {
            slot,
            spec,
            render,
            mins,
            counts,
            ..
        } => {
            render.absorb(&view.slots[*slot].render);
            let missing = spec.missing;
            let push_val = |mins: &mut Vec<f64>,
                            counts: &mut Vec<u64>,
                            oi: usize,
                            v: f64,
                            tracker: &mut AggMemoryTracker<'_>|
             -> QuorixResult<()> {
                grow_f64(mins, oi, f64::INFINITY, tracker)?;
                grow_u64(counts, oi, tracker)?;
                if counts[oi] == 0 || v < mins[oi] {
                    mins[oi] = v;
                }
                counts[oi] += 1;
                Ok(())
            };
            if view.slots[*slot].kind.is_none() {
                if let Some(mv) = missing {
                    for &p in parent_ords {
                        push_val(mins, counts, p as usize, mv, tracker)?;
                    }
                }
            } else if !view.slots[*slot].multi_valued {
                if let Some((presence, Some(kind))) = load_single_f64_for_slot(view, *slot, bufs)? {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        let r = rel as usize;
                        if present(&presence, r) {
                            let v = read_cached_f64(bufs, *slot, kind, r);
                            push_val(mins, counts, p as usize, v, tracker)?;
                        } else if let Some(mv) = missing {
                            push_val(mins, counts, p as usize, mv, tracker)?;
                        }
                    }
                }
            } else if let Some(mv_batch) = view.ensure_f64_mv(*slot, bufs)? {
                for (&rel, &p) in rels.iter().zip(parent_ords) {
                    let s = mv_batch.slice(rel as usize);
                    if s.is_empty() {
                        if let Some(mv) = missing {
                            push_val(mins, counts, p as usize, mv, tracker)?;
                        }
                    } else {
                        for &v in s {
                            push_val(mins, counts, p as usize, v, tracker)?;
                        }
                    }
                }
            }
        }
        NodeState::Max {
            slot,
            spec,
            render,
            maxs,
            counts,
            ..
        } => {
            render.absorb(&view.slots[*slot].render);
            let missing = spec.missing;
            let push_val = |maxs: &mut Vec<f64>,
                            counts: &mut Vec<u64>,
                            oi: usize,
                            v: f64,
                            tracker: &mut AggMemoryTracker<'_>|
             -> QuorixResult<()> {
                grow_f64(maxs, oi, f64::NEG_INFINITY, tracker)?;
                grow_u64(counts, oi, tracker)?;
                if counts[oi] == 0 || v > maxs[oi] {
                    maxs[oi] = v;
                }
                counts[oi] += 1;
                Ok(())
            };
            if view.slots[*slot].kind.is_none() {
                if let Some(mv) = missing {
                    for &p in parent_ords {
                        push_val(maxs, counts, p as usize, mv, tracker)?;
                    }
                }
            } else if !view.slots[*slot].multi_valued {
                if let Some((presence, Some(kind))) = load_single_f64_for_slot(view, *slot, bufs)? {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        let r = rel as usize;
                        if present(&presence, r) {
                            let v = read_cached_f64(bufs, *slot, kind, r);
                            push_val(maxs, counts, p as usize, v, tracker)?;
                        } else if let Some(mv) = missing {
                            push_val(maxs, counts, p as usize, mv, tracker)?;
                        }
                    }
                }
            } else if let Some(mv_batch) = view.ensure_f64_mv(*slot, bufs)? {
                for (&rel, &p) in rels.iter().zip(parent_ords) {
                    let s = mv_batch.slice(rel as usize);
                    if s.is_empty() {
                        if let Some(mv) = missing {
                            push_val(maxs, counts, p as usize, mv, tracker)?;
                        }
                    } else {
                        for &v in s {
                            push_val(maxs, counts, p as usize, v, tracker)?;
                        }
                    }
                }
            }
        }
        NodeState::ValueCount { slot, counts, .. } => {
            if let Some(kind) = view.slots[*slot].kind {
                if !view.slots[*slot].multi_valued {
                    let presence = if kind == ColumnKind::SortedKeyword {
                        view.ensure_ord_sv(*slot, bufs)?.map(|b| b.presence)
                    } else {
                        load_single_f64_for_slot(view, *slot, bufs)?.map(|(p, _)| p)
                    };
                    if let Some(presence) = presence {
                        for (&rel, &p) in rels.iter().zip(parent_ords) {
                            if present(&presence, rel as usize) {
                                let oi = p as usize;
                                grow_u64(counts, oi, tracker)?;
                                counts[oi] += 1;
                            }
                        }
                    }
                } else if kind == ColumnKind::SortedKeyword {
                    if let Some(mv) = view.ensure_ord_mv(*slot, bufs)? {
                        for (&rel, &p) in rels.iter().zip(parent_ords) {
                            let n = mv.slice(rel as usize).len() as u64;
                            if n > 0 {
                                let oi = p as usize;
                                grow_u64(counts, oi, tracker)?;
                                counts[oi] += n;
                            }
                        }
                    }
                } else if let Some(mv) = view.ensure_f64_mv(*slot, bufs)? {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        let n = mv.slice(rel as usize).len() as u64;
                        if n > 0 {
                            let oi = p as usize;
                            grow_u64(counts, oi, tracker)?;
                            counts[oi] += n;
                        }
                    }
                }
            }
        }
        NodeState::Stats {
            slot,
            spec,
            render,
            sums,
            deltas,
            mins,
            maxs,
            counts,
            ..
        } => {
            render.absorb(&view.slots[*slot].render);
            let missing = spec.missing;
            let mut missing_ords: Vec<u32> = Vec::new();
            if view.slots[*slot].kind.is_none() {
                if let Some(mv) = missing {
                    for &p in parent_ords {
                        let oi = p as usize;
                        grow_f64(sums, oi, 0.0, tracker)?;
                        grow_f64(deltas, oi, 0.0, tracker)?;
                        grow_f64(mins, oi, f64::INFINITY, tracker)?;
                        grow_f64(maxs, oi, f64::NEG_INFINITY, tracker)?;
                        grow_u64(counts, oi, tracker)?;
                        if counts[oi] == 0 {
                            mins[oi] = mv;
                            maxs[oi] = mv;
                        } else {
                            if mv < mins[oi] {
                                mins[oi] = mv;
                            }
                            if mv > maxs[oi] {
                                maxs[oi] = mv;
                            }
                        }
                        kahan_add(&mut sums[oi], &mut deltas[oi], mv);
                        counts[oi] += 1;
                    }
                }
            } else if !view.slots[*slot].multi_valued {
                if let Some((presence, Some(kind))) = load_single_f64_for_slot(view, *slot, bufs)? {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        let r = rel as usize;
                        if present(&presence, r) {
                            let v = read_cached_f64(bufs, *slot, kind, r);
                            let oi = p as usize;
                            grow_f64(sums, oi, 0.0, tracker)?;
                            grow_f64(deltas, oi, 0.0, tracker)?;
                            grow_f64(mins, oi, f64::INFINITY, tracker)?;
                            grow_f64(maxs, oi, f64::NEG_INFINITY, tracker)?;
                            grow_u64(counts, oi, tracker)?;
                            if counts[oi] == 0 {
                                mins[oi] = v;
                                maxs[oi] = v;
                            } else {
                                if v < mins[oi] {
                                    mins[oi] = v;
                                }
                                if v > maxs[oi] {
                                    maxs[oi] = v;
                                }
                            }
                            kahan_add(&mut sums[oi], &mut deltas[oi], v);
                            counts[oi] += 1;
                        } else if missing.is_some() {
                            missing_ords.push(p);
                        }
                    }
                }
            } else if let Some(mv_batch) = view.ensure_f64_mv(*slot, bufs)? {
                for (&rel, &p) in rels.iter().zip(parent_ords) {
                    let s = mv_batch.slice(rel as usize);
                    if s.is_empty() {
                        if missing.is_some() {
                            missing_ords.push(p);
                        }
                    } else {
                        let oi = p as usize;
                        grow_f64(sums, oi, 0.0, tracker)?;
                        grow_f64(deltas, oi, 0.0, tracker)?;
                        grow_f64(mins, oi, f64::INFINITY, tracker)?;
                        grow_f64(maxs, oi, f64::NEG_INFINITY, tracker)?;
                        grow_u64(counts, oi, tracker)?;
                        for &v in s {
                            if counts[oi] == 0 {
                                mins[oi] = v;
                                maxs[oi] = v;
                            } else {
                                if v < mins[oi] {
                                    mins[oi] = v;
                                }
                                if v > maxs[oi] {
                                    maxs[oi] = v;
                                }
                            }
                            kahan_add(&mut sums[oi], &mut deltas[oi], v);
                            counts[oi] += 1;
                        }
                    }
                }
            }
            if let Some(mv) = missing {
                for p in missing_ords {
                    let oi = p as usize;
                    grow_f64(sums, oi, 0.0, tracker)?;
                    grow_f64(deltas, oi, 0.0, tracker)?;
                    grow_f64(mins, oi, f64::INFINITY, tracker)?;
                    grow_f64(maxs, oi, f64::NEG_INFINITY, tracker)?;
                    grow_u64(counts, oi, tracker)?;
                    if counts[oi] == 0 {
                        mins[oi] = mv;
                        maxs[oi] = mv;
                    } else {
                        if mv < mins[oi] {
                            mins[oi] = mv;
                        }
                        if mv > maxs[oi] {
                            maxs[oi] = mv;
                        }
                    }
                    kahan_add(&mut sums[oi], &mut deltas[oi], mv);
                    counts[oi] += 1;
                }
            }
        }
        NodeState::Cardinality {
            slot,
            spec,
            hlls,
            last_reserved,
            ..
        } => {
            let missing_hash = spec.missing.as_ref().map(hash_missing);
            let insert = |p: u32,
                          h: u64,
                          hlls: &mut HashMap<u32, Box<HllPlusPlus>>,
                          last_reserved: &mut HashMap<u32, u64>,
                          tracker: &mut AggMemoryTracker<'_>|
             -> QuorixResult<()> {
                let entry = match hlls.entry(p) {
                    hashbrown::hash_map::Entry::Occupied(e) => e.into_mut(),
                    hashbrown::hash_map::Entry::Vacant(e) => {
                        let base = core::mem::size_of::<HllPlusPlus>() as u64;
                        tracker.reserve(base)?;
                        last_reserved.insert(p, base);
                        e.insert(Box::new(HllPlusPlus::new(spec.precision_threshold)))
                    }
                };
                // Reserve exact worst-case sparse growth or dense promotion before inserting.
                let next_bytes = entry.next_insert_bytes();
                let prev = last_reserved.get(&p).copied().unwrap_or(0);
                let cur = entry.estimated_bytes();
                let need = cur.saturating_add(next_bytes);
                if need > prev {
                    tracker.reserve(need - prev)?;
                    last_reserved.insert(p, need);
                }
                entry.insert_hash(h);
                let after = entry.estimated_bytes();
                let prev2 = last_reserved.get(&p).copied().unwrap_or(0);
                if after > prev2 {
                    tracker.reserve(after - prev2)?;
                    last_reserved.insert(p, after);
                }
                Ok(())
            };
            match view.slots[*slot].kind {
                None => {
                    if let Some(mh) = missing_hash {
                        for &p in parent_ords {
                            insert(p, mh, hlls, last_reserved, tracker)?;
                        }
                    }
                }
                Some(ColumnKind::SortedKeyword) => {
                    if !view.slots[*slot].multi_valued {
                        if let Some(b) = view.ensure_ord_sv(*slot, bufs)? {
                            let presence = b.presence;
                            let ords = b.vals;
                            for (&rel, &p) in rels.iter().zip(parent_ords) {
                                let r = rel as usize;
                                if present(&presence, r) {
                                    if let Some(h) = view.ord_hash(*slot, ords[r], bufs)? {
                                        insert(p, h, hlls, last_reserved, tracker)?;
                                    }
                                } else if let Some(mh) = missing_hash {
                                    insert(p, mh, hlls, last_reserved, tracker)?;
                                }
                            }
                        }
                    } else if let Some(mv) = view.ensure_ord_mv(*slot, bufs)? {
                        let mv_owned: Vec<Vec<u32>> = rels
                            .iter()
                            .map(|&rel| mv.slice(rel as usize).to_vec())
                            .collect();
                        for (s, &p) in mv_owned.iter().zip(parent_ords) {
                            if s.is_empty() {
                                if let Some(mh) = missing_hash {
                                    insert(p, mh, hlls, last_reserved, tracker)?;
                                }
                            } else {
                                for &ord in s {
                                    if let Some(h) = view.ord_hash(*slot, ord, bufs)? {
                                        insert(p, h, hlls, last_reserved, tracker)?;
                                    }
                                }
                            }
                        }
                    }
                }
                Some(kind) => {
                    if !view.slots[*slot].multi_valued {
                        if let Some((presence, Some(_))) =
                            load_single_f64_for_slot(view, *slot, bufs)?
                        {
                            for (&rel, &p) in rels.iter().zip(parent_ords) {
                                let r = rel as usize;
                                if present(&presence, r) {
                                    let h = hash_numeric_cached(bufs, *slot, kind, r);
                                    insert(p, h, hlls, last_reserved, tracker)?;
                                } else if let Some(mh) = missing_hash {
                                    insert(p, mh, hlls, last_reserved, tracker)?;
                                }
                            }
                        }
                    } else if matches!(kind, ColumnKind::NumericF64 | ColumnKind::NumericU64)
                        && let Some(mv) = view.ensure_f64_mv(*slot, bufs)?
                    {
                        for (&rel, &p) in rels.iter().zip(parent_ords) {
                            let s = mv.slice(rel as usize);
                            if s.is_empty() {
                                if let Some(mh) = missing_hash {
                                    insert(p, mh, hlls, last_reserved, tracker)?;
                                }
                            } else {
                                for &v in s {
                                    let h = hash64(&v.to_bits().to_le_bytes());
                                    insert(p, h, hlls, last_reserved, tracker)?;
                                }
                            }
                        }
                    } else if let Some(mv) = view.ensure_i64_mv(*slot, bufs)? {
                        for (&rel, &p) in rels.iter().zip(parent_ords) {
                            let s = mv.slice(rel as usize);
                            if s.is_empty() {
                                if let Some(mh) = missing_hash {
                                    insert(p, mh, hlls, last_reserved, tracker)?;
                                }
                            } else {
                                for &v in s {
                                    let h = match kind {
                                        ColumnKind::Boolean => hash64(&[u8::from(v != 0)]),
                                        _ => hash64(&v.to_le_bytes()),
                                    };
                                    insert(p, h, hlls, last_reserved, tracker)?;
                                }
                            }
                        }
                    }
                }
            }
        }
        NodeState::Percentiles {
            slot,
            spec,
            render,
            sketches,
            ..
        } => {
            render.absorb(&view.slots[*slot].render);
            let missing = spec.missing;
            let push_one = |p: u32,
                            v: f64,
                            sketches: &mut HashMap<u32, Box<LazyPctState>>,
                            tracker: &mut AggMemoryTracker<'_>|
             -> QuorixResult<()> {
                let st = match sketches.entry(p) {
                    hashbrown::hash_map::Entry::Occupied(e) => e.into_mut(),
                    hashbrown::hash_map::Entry::Vacant(e) => {
                        tracker.reserve(core::mem::size_of::<LazyPctState>() as u64)?;
                        e.insert(Box::new(LazyPctState::new(spec.clone(), owner)))
                    }
                };
                st.ensure_owner(owner);
                st.reserve_extra(st.sketch.next_push_bytes(v), tracker)?;
                st.sketch.push(v);
                st.account_growth(tracker)?;
                Ok(())
            };
            if view.slots[*slot].kind.is_none() {
                if let Some(mv) = missing {
                    for &p in parent_ords {
                        push_one(p, mv, sketches, tracker)?;
                    }
                }
            } else if !view.slots[*slot].multi_valued {
                if let Some((presence, Some(kind))) = load_single_f64_for_slot(view, *slot, bufs)? {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        let r = rel as usize;
                        if present(&presence, r) {
                            let v = read_cached_f64(bufs, *slot, kind, r);
                            push_one(p, v, sketches, tracker)?;
                        } else if let Some(mv) = missing {
                            push_one(p, mv, sketches, tracker)?;
                        }
                    }
                }
            } else if let Some(mv_batch) = view.ensure_f64_mv(*slot, bufs)? {
                for (&rel, &p) in rels.iter().zip(parent_ords) {
                    let s = mv_batch.slice(rel as usize);
                    if s.is_empty() {
                        if let Some(mv) = missing {
                            push_one(p, mv, sketches, tracker)?;
                        }
                    } else {
                        for &v in s {
                            push_one(p, v, sketches, tracker)?;
                        }
                    }
                }
            }
        }
        NodeState::TopHits {
            spec,
            collectors,
            sorts,
            sort_field_slots,
            scratch,
            ..
        } => {
            let sort_dvs: Vec<Option<&ScopedDocValues<'_>>> = sort_field_slots
                .iter()
                .map(|slot_opt| slot_opt.and_then(|s| view.slots[s].raw_dv.as_ref()))
                .collect();
            let _ = sorts;
            for (&rel, &p) in rels.iter().zip(parent_ords) {
                let doc_id = view.base_doc + u32::from(rel);
                let col = match collectors.entry(p) {
                    hashbrown::hash_map::Entry::Occupied(e) => e.into_mut(),
                    hashbrown::hash_map::Entry::Vacant(e) => {
                        e.insert(Box::new(TopHitsCollector::new(spec.clone(), tracker)?))
                    }
                };
                col.push_doc(
                    seg_idx, doc_id, segment, sec, ctx, &sort_dvs, scratch, tracker,
                )?;
            }
        }
        NodeState::Fallback {
            docs, seg_count, ..
        } => {
            for (&rel, &p) in rels.iter().zip(parent_ords) {
                let doc_id = view.base_doc + u32::from(rel);
                let per_seg = match docs.entry(p) {
                    hashbrown::hash_map::Entry::Occupied(e) => e.into_mut(),
                    hashbrown::hash_map::Entry::Vacant(e) => {
                        let bytes = (*seg_count as u64)
                            .saturating_mul(core::mem::size_of::<Vec<u32>>() as u64)
                            .saturating_add(16);
                        tracker.reserve(bytes)?;
                        e.insert(vec![Vec::new(); *seg_count])
                    }
                };
                if per_seg[seg_idx].len() == per_seg[seg_idx].capacity() {
                    let grow = per_seg[seg_idx].capacity().max(4) as u64;
                    tracker.reserve(grow.saturating_mul(core::mem::size_of::<u32>() as u64))?;
                }
                per_seg[seg_idx].push(doc_id);
            }
        }
        NodeState::DateHistogram {
            slot,
            tz,
            offset_ms,
            missing_ms,
            hard_bounds_ms,
            fixed_utc_ms,
            step,
            ord_map,
            dm_cache,
            per_parent_count,
            children_by_parent,
            doc_counts,
            dedup,
            out_rels,
            out_ords,
            children,
            ..
        } => {
            out_rels.clear();
            out_ords.clear();
            let is_mv = view.slots[*slot].multi_valued;
            if is_mv {
                dedup.reset_batch();
            }
            let bucket_key = |ts: i64| -> QuorixResult<Option<i64>> {
                if let Some((hmin, hmax)) = *hard_bounds_ms
                    && (ts < hmin || ts > hmax)
                {
                    return Ok(None);
                }
                if let Some(interval_ms) = *fixed_utc_ms {
                    let b = ts.wrapping_sub(*offset_ms).div_euclid(interval_ms);
                    Ok(Some(
                        b.saturating_mul(interval_ms).saturating_add(*offset_ms),
                    ))
                } else if let Some(ref st) = *step {
                    let shifted = ts.wrapping_sub(*offset_ms);
                    Ok(Some(st.floor(shifted, tz)?.saturating_add(*offset_ms)))
                } else {
                    Ok(None)
                }
            };
            let mut emit = |rel: u16, p: u32, ts: i64| -> QuorixResult<()> {
                let Some(key_ms) = bucket_key(ts)? else {
                    return Ok(());
                };
                let child_ord = intern_bucket_ord_i64(
                    ord_map,
                    dm_cache,
                    per_parent_count,
                    children_by_parent,
                    doc_counts,
                    p,
                    key_ms,
                    max_buckets,
                    tracker,
                )?;
                if is_mv && !dedup.first_time(u32::from(rel), p, child_ord) {
                    return Ok(());
                }
                doc_counts[child_ord as usize] += 1;
                out_rels.push(rel);
                out_ords.push(child_ord);
                Ok(())
            };
            if view.slots[*slot].kind.is_none() {
                if let Some(ms) = *missing_ms {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        emit(rel, p, ms)?;
                    }
                }
            } else if !is_mv {
                if let Some(kind) = view.slots[*slot].kind {
                    let presence = match kind {
                        ColumnKind::DateMillis | ColumnKind::NumericI64 => {
                            view.ensure_i64_sv(*slot, bufs)?.map(|b| b.presence)
                        }
                        ColumnKind::NumericU64 => {
                            view.ensure_u64_sv(*slot, bufs)?.map(|b| b.presence)
                        }
                        ColumnKind::NumericF64 => {
                            view.ensure_f64_sv(*slot, bufs)?.map(|b| b.presence)
                        }
                        ColumnKind::Boolean => {
                            view.ensure_bool_sv(*slot, bufs)?.map(|b| b.presence)
                        }
                        ColumnKind::SortedKeyword => None,
                    };
                    if let Some(presence) = presence {
                        for (&rel, &p) in rels.iter().zip(parent_ords) {
                            let r = rel as usize;
                            if present(&presence, r) {
                                let ts = read_cached_i64(bufs, *slot, kind, r);
                                emit(rel, p, ts)?;
                            } else if let Some(ms) = *missing_ms {
                                emit(rel, p, ms)?;
                            }
                        }
                    }
                }
            } else if let Some(mv) = view.ensure_i64_mv(*slot, bufs)? {
                let mv_owned: Vec<Vec<i64>> = rels
                    .iter()
                    .map(|&rel| mv.slice(rel as usize).to_vec())
                    .collect();
                for ((&rel, &p), vals) in rels.iter().zip(parent_ords).zip(&mv_owned) {
                    if vals.is_empty() {
                        if let Some(ms) = *missing_ms {
                            emit(rel, p, ms)?;
                        }
                    } else {
                        for &ts in vals {
                            emit(rel, p, ts)?;
                        }
                    }
                }
            }
            flush_children(
                children, seg_idx, segment, sec, ctx, view, bufs, out_rels, out_ords, tracker,
            )?;
        }
        NodeState::Histogram {
            spec,
            slot,
            interval,
            offset,
            ord_map,
            dm_cache,
            per_parent_count,
            children_by_parent,
            doc_counts,
            dedup,
            out_rels,
            out_ords,
            children,
            ..
        } => {
            out_rels.clear();
            out_ords.clear();
            let is_mv = view.slots[*slot].multi_valued;
            if is_mv {
                dedup.reset_batch();
            }
            let missing = spec.missing;
            let mut emit = |rel: u16, p: u32, v: f64| -> QuorixResult<()> {
                if !v.is_finite() {
                    return Ok(());
                }
                let b = numeric_bucket_index(v, *interval, *offset);
                if outside_hard_bounds(spec, b, *interval, *offset) {
                    return Ok(());
                }
                let child_ord = intern_bucket_ord_i64(
                    ord_map,
                    dm_cache,
                    per_parent_count,
                    children_by_parent,
                    doc_counts,
                    p,
                    b,
                    max_buckets,
                    tracker,
                )?;
                if is_mv && !dedup.first_time(u32::from(rel), p, child_ord) {
                    return Ok(());
                }
                doc_counts[child_ord as usize] += 1;
                out_rels.push(rel);
                out_ords.push(child_ord);
                Ok(())
            };
            if view.slots[*slot].kind.is_none() {
                if let Some(mv) = missing {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        emit(rel, p, mv)?;
                    }
                }
            } else if !is_mv {
                if let Some((presence, Some(kind))) = load_single_f64_for_slot(view, *slot, bufs)? {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        let r = rel as usize;
                        if present(&presence, r) {
                            emit(rel, p, read_cached_f64(bufs, *slot, kind, r))?;
                        } else if let Some(mv) = missing {
                            emit(rel, p, mv)?;
                        }
                    }
                }
            } else if let Some(mv_batch) = view.ensure_f64_mv(*slot, bufs)? {
                let mv_owned: Vec<Vec<f64>> = rels
                    .iter()
                    .map(|&rel| mv_batch.slice(rel as usize).to_vec())
                    .collect();
                for ((&rel, &p), vals) in rels.iter().zip(parent_ords).zip(&mv_owned) {
                    if vals.is_empty() {
                        if let Some(mv) = missing {
                            emit(rel, p, mv)?;
                        }
                    } else {
                        for &v in vals {
                            emit(rel, p, v)?;
                        }
                    }
                }
            }
            flush_children(
                children, seg_idx, segment, sec, ctx, view, bufs, out_rels, out_ords, tracker,
            )?;
        }
        NodeState::Range {
            spec,
            slot,
            match_bounds,
            ord_map,
            doc_counts,
            dedup,
            children,
            ..
        } => {
            let mut out_rels = Vec::with_capacity(rels.len());
            let mut out_ords = Vec::with_capacity(rels.len());
            let is_mv = view.slots[*slot].multi_valued;
            if is_mv {
                dedup.reset_batch();
            }
            let missing = spec.missing;
            let mut emit_val = |rel: u16, p: u32, v: f64| -> QuorixResult<()> {
                if !v.is_finite() {
                    return Ok(());
                }
                for (i, &(from, to)) in match_bounds.iter().enumerate() {
                    if from.is_none_or(|f| v >= f) && to.is_none_or(|t| v < t) {
                        let child_ord = match ord_map.get(&(p, i)) {
                            Some(&o) => o,
                            None => {
                                let o = doc_counts.len() as u32;
                                tracker.reserve(32)?;
                                doc_counts.push(0);
                                ord_map.insert((p, i), o);
                                o
                            }
                        };
                        if is_mv && !dedup.first_time(u32::from(rel), p, child_ord) {
                            continue;
                        }
                        doc_counts[child_ord as usize] += 1;
                        out_rels.push(rel);
                        out_ords.push(child_ord);
                    }
                }
                Ok(())
            };
            if view.slots[*slot].kind.is_none() {
                if let Some(mv) = missing {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        emit_val(rel, p, mv)?;
                    }
                }
            } else if !is_mv {
                if let Some((presence, Some(kind))) = load_single_f64_for_slot(view, *slot, bufs)? {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        let r = rel as usize;
                        if present(&presence, r) {
                            emit_val(rel, p, read_cached_f64(bufs, *slot, kind, r))?;
                        } else if let Some(mv) = missing {
                            emit_val(rel, p, mv)?;
                        }
                    }
                }
            } else if let Some(mv_batch) = view.ensure_f64_mv(*slot, bufs)? {
                let mv_owned: Vec<Vec<f64>> = rels
                    .iter()
                    .map(|&rel| mv_batch.slice(rel as usize).to_vec())
                    .collect();
                for ((&rel, &p), vals) in rels.iter().zip(parent_ords).zip(&mv_owned) {
                    if vals.is_empty() {
                        if let Some(mv) = missing {
                            emit_val(rel, p, mv)?;
                        }
                    } else {
                        for &v in vals {
                            emit_val(rel, p, v)?;
                        }
                    }
                }
            }
            flush_children(
                children,
                seg_idx,
                segment,
                sec,
                ctx,
                view,
                bufs,
                &mut out_rels,
                &mut out_ords,
                tracker,
            )?;
        }
        NodeState::DateRange {
            slot,
            compiled,
            missing_ms,
            ord_map,
            doc_counts,
            dedup,
            children,
            ..
        } => {
            let mut out_rels = Vec::with_capacity(rels.len());
            let mut out_ords = Vec::with_capacity(rels.len());
            let is_mv = view.slots[*slot].multi_valued;
            if is_mv {
                dedup.reset_batch();
            }
            let mut emit_ts = |rel: u16, p: u32, ts: i64| -> QuorixResult<()> {
                for (i, r) in compiled.iter().enumerate() {
                    if r.from.is_none_or(|f| ts >= f) && r.to.is_none_or(|t| ts < t) {
                        let child_ord = match ord_map.get(&(p, i)) {
                            Some(&o) => o,
                            None => {
                                let o = doc_counts.len() as u32;
                                tracker.reserve(32)?;
                                doc_counts.push(0);
                                ord_map.insert((p, i), o);
                                o
                            }
                        };
                        if is_mv && !dedup.first_time(u32::from(rel), p, child_ord) {
                            continue;
                        }
                        doc_counts[child_ord as usize] += 1;
                        out_rels.push(rel);
                        out_ords.push(child_ord);
                    }
                }
                Ok(())
            };
            if view.slots[*slot].kind.is_none() {
                if let Some(ms) = *missing_ms {
                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                        emit_ts(rel, p, ms)?;
                    }
                }
            } else if !is_mv {
                if let Some(kind) = view.slots[*slot].kind {
                    let presence = match kind {
                        ColumnKind::DateMillis | ColumnKind::NumericI64 => {
                            view.ensure_i64_sv(*slot, bufs)?.map(|b| b.presence)
                        }
                        ColumnKind::NumericU64 => {
                            view.ensure_u64_sv(*slot, bufs)?.map(|b| b.presence)
                        }
                        ColumnKind::NumericF64 => {
                            view.ensure_f64_sv(*slot, bufs)?.map(|b| b.presence)
                        }
                        ColumnKind::Boolean => {
                            view.ensure_bool_sv(*slot, bufs)?.map(|b| b.presence)
                        }
                        ColumnKind::SortedKeyword => None,
                    };
                    if let Some(presence) = presence {
                        for (&rel, &p) in rels.iter().zip(parent_ords) {
                            let r = rel as usize;
                            if present(&presence, r) {
                                emit_ts(rel, p, read_cached_i64(bufs, *slot, kind, r))?;
                            } else if let Some(ms) = *missing_ms {
                                emit_ts(rel, p, ms)?;
                            }
                        }
                    }
                }
            } else if let Some(mv) = view.ensure_i64_mv(*slot, bufs)? {
                let mv_owned: Vec<Vec<i64>> = rels
                    .iter()
                    .map(|&rel| mv.slice(rel as usize).to_vec())
                    .collect();
                for ((&rel, &p), vals) in rels.iter().zip(parent_ords).zip(&mv_owned) {
                    if vals.is_empty() {
                        if let Some(ms) = *missing_ms {
                            emit_ts(rel, p, ms)?;
                        }
                    } else {
                        for &ts in vals {
                            emit_ts(rel, p, ts)?;
                        }
                    }
                }
            }
            flush_children(
                children,
                seg_idx,
                segment,
                sec,
                ctx,
                view,
                bufs,
                &mut out_rels,
                &mut out_ords,
                tracker,
            )?;
        }
        NodeState::Filters {
            spec,
            keys,
            seg_bitsets,
            ord_map,
            doc_counts,
            children,
            ..
        } => {
            let mut out_rels = Vec::with_capacity(rels.len());
            let mut out_ords = Vec::with_capacity(rels.len());
            let n = keys.len();
            let bitsets = &seg_bitsets[seg_idx];
            for (&rel, &p) in rels.iter().zip(parent_ords) {
                let doc_id = view.base_doc + u32::from(rel);
                let mut matched_any = false;
                for (i, bits) in bitsets.iter().enumerate() {
                    if bit_is_set(bits, doc_id) {
                        matched_any = true;
                        let child_ord = match ord_map.get(&(p, i)) {
                            Some(&o) => o,
                            None => {
                                let o = doc_counts.len() as u32;
                                tracker.reserve(32)?;
                                doc_counts.push(0);
                                ord_map.insert((p, i), o);
                                o
                            }
                        };
                        doc_counts[child_ord as usize] += 1;
                        out_rels.push(rel);
                        out_ords.push(child_ord);
                        if out_rels.len() == MAX_CHUNK {
                            flush_children(
                                children,
                                seg_idx,
                                segment,
                                sec,
                                ctx,
                                view,
                                bufs,
                                &mut out_rels,
                                &mut out_ords,
                                tracker,
                            )?;
                        }
                    }
                }
                if !matched_any && spec.other_bucket {
                    let child_ord = match ord_map.get(&(p, n)) {
                        Some(&o) => o,
                        None => {
                            let o = doc_counts.len() as u32;
                            tracker.reserve(32)?;
                            doc_counts.push(0);
                            ord_map.insert((p, n), o);
                            o
                        }
                    };
                    doc_counts[child_ord as usize] += 1;
                    out_rels.push(rel);
                    out_ords.push(child_ord);
                    if out_rels.len() == MAX_CHUNK {
                        flush_children(
                            children,
                            seg_idx,
                            segment,
                            sec,
                            ctx,
                            view,
                            bufs,
                            &mut out_rels,
                            &mut out_ords,
                            tracker,
                        )?;
                    }
                }
            }
            flush_children(
                children,
                seg_idx,
                segment,
                sec,
                ctx,
                view,
                bufs,
                &mut out_rels,
                &mut out_ords,
                tracker,
            )?;
        }
        NodeState::Terms {
            spec,
            slot,
            col_kind,
            date_format,
            filters,
            interned_keys,
            key_to_id,
            seg_ord_map,
            seg_ord_dense,
            ord_map,
            dm_cache,
            per_parent_count,
            children_by_parent,
            doc_counts,
            dedup,
            dense_ords,
            dense_stride,
            out_rels,
            out_ords,
            preselected,
            children,
            ..
        } => {
            out_rels.clear();
            out_ords.clear();
            let is_mv = view.slots[*slot].multi_valued;
            if is_mv {
                dedup.reset_batch();
            }
            let allowed_set = preselected.as_ref().map(|(_, s, _)| s);
            let allowed_kw_bytes = preselected.as_ref().map(|(_, _, b)| b);
            let missing_key_id: Option<u32> = spec.missing.as_ref().and_then(|m| {
                let bk = match *col_kind {
                    Some(k) => crate::terms::missing_bucket_key(m, k),
                    None => m.to_bucket_key(),
                };
                if !filters.accepts(&bk.as_filter_string()) {
                    return None;
                }
                if let Some(allowed) = allowed_set
                    && !allowed.contains(&EqBucketKey(bk.clone()))
                {
                    return None;
                }
                Some(intern_key(interned_keys, key_to_id, bk))
            });
            // Reserve dense local-ordinal cache for sorted keywords before borrowing `tracker` in
            // the `emit_key_id` closure.
            if matches!(view.slots[*slot].kind, Some(ColumnKind::SortedKeyword))
                && seg_ord_dense.is_none()
                && let Some(dv) = view.slots[*slot].dv.as_ref()
                && let Ok(Some(tc)) = dv.term_count()
                && (tc as usize) <= DENSE_ORD_CACHE_LIMIT
            {
                let bytes = (tc as u64).saturating_mul(core::mem::size_of::<u32>() as u64);
                tracker.reserve(bytes)?;
                *seg_ord_dense = Some(vec![UNSET_KEY; tc as usize]);
            }
            let mut emit_key_id = |rel: u16, p: u32, key_id: u32| -> QuorixResult<()> {
                let pu = p as usize;
                let ku = key_id as usize;
                let child_ord = if pu < DENSE_MAX_PARENTS && ku < DENSE_MAX_KEYS {
                    if *dense_stride <= ku {
                        let new_stride = (ku + 1).next_power_of_two().clamp(64, DENSE_MAX_KEYS);
                        let cur_parents = dense_ords.len().checked_div(*dense_stride).map_or_else(
                            || (pu + 1).next_power_of_two().clamp(8, DENSE_MAX_PARENTS),
                            |rows| rows.max(pu + 1),
                        );
                        if cur_parents.saturating_mul(new_stride) <= DENSE_PAIR_LIMIT {
                            let new_len = cur_parents * new_stride;
                            let delta = (new_len.saturating_sub(dense_ords.len()) as u64)
                                .saturating_mul(core::mem::size_of::<u32>() as u64);
                            tracker.reserve(delta)?;
                            let mut next = vec![UNSET_KEY; new_len];
                            if let Some(old_rows) = dense_ords.len().checked_div(*dense_stride) {
                                for r in 0..old_rows {
                                    let src =
                                        &dense_ords[r * *dense_stride..(r + 1) * *dense_stride];
                                    next[r * new_stride..r * new_stride + *dense_stride]
                                        .copy_from_slice(src);
                                }
                            }
                            *dense_ords = next;
                            *dense_stride = new_stride;
                        }
                    }
                    if *dense_stride > ku
                        && pu.saturating_mul(*dense_stride) + ku >= dense_ords.len()
                    {
                        let new_parents = (pu + 1).next_power_of_two().min(DENSE_MAX_PARENTS);
                        let new_len = new_parents * *dense_stride;
                        if new_len <= DENSE_PAIR_LIMIT {
                            let delta = (new_len.saturating_sub(dense_ords.len()) as u64)
                                .saturating_mul(core::mem::size_of::<u32>() as u64);
                            tracker.reserve(delta)?;
                            dense_ords.resize(new_len, UNSET_KEY);
                        }
                    }
                    let idx = pu.saturating_mul(*dense_stride) + ku;
                    if *dense_stride > ku && idx < dense_ords.len() {
                        let cached = dense_ords[idx];
                        if cached != UNSET_KEY {
                            cached
                        } else {
                            let ord = intern_bucket_ord_u32(
                                ord_map,
                                dm_cache,
                                per_parent_count,
                                children_by_parent,
                                doc_counts,
                                p,
                                key_id,
                                max_buckets,
                                tracker,
                            )?;
                            dense_ords[idx] = ord;
                            ord
                        }
                    } else {
                        intern_bucket_ord_u32(
                            ord_map,
                            dm_cache,
                            per_parent_count,
                            children_by_parent,
                            doc_counts,
                            p,
                            key_id,
                            max_buckets,
                            tracker,
                        )?
                    }
                } else {
                    intern_bucket_ord_u32(
                        ord_map,
                        dm_cache,
                        per_parent_count,
                        children_by_parent,
                        doc_counts,
                        p,
                        key_id,
                        max_buckets,
                        tracker,
                    )?
                };
                if is_mv && !dedup.first_time(u32::from(rel), p, child_ord) {
                    return Ok(());
                }
                doc_counts[child_ord as usize] += 1;
                out_rels.push(rel);
                out_ords.push(child_ord);
                Ok(())
            };
            match view.slots[*slot].kind {
                None => {
                    if let Some(mk) = missing_key_id {
                        for (&rel, &p) in rels.iter().zip(parent_ords) {
                            emit_key_id(rel, p, mk)?;
                        }
                    }
                }
                Some(ColumnKind::SortedKeyword) => {
                    let resolve_ord = |seg_ord: u32,
                                       bufs: &mut [SlotBuffers],
                                       interned_keys: &mut Vec<BucketKey>,
                                       key_to_id: &mut HashMap<EqBucketKey, u32>,
                                       seg_ord_map: &mut HashMap<u32, Option<u32>>,
                                       seg_ord_dense: &mut Option<Vec<u32>>|
                     -> QuorixResult<Option<u32>> {
                        if let Some(dense) = seg_ord_dense.as_deref()
                            && let Some(&cached) = dense.get(seg_ord as usize)
                        {
                            if cached == UNSET_KEY {
                                // fall through to decode
                            } else if cached == REJECTED_KEY {
                                return Ok(None);
                            } else {
                                return Ok(Some(cached));
                            }
                        } else if let Some(&cached) = seg_ord_map.get(&seg_ord) {
                            return Ok(cached);
                        }
                        let Some(dv) = view.slots[*slot].dv.as_ref() else {
                            return Ok(None);
                        };
                        let sb = &mut bufs[*slot];
                        sb.term_buf.clear();
                        let ok = dv
                            .decode_ord_into(seg_ord, &mut sb.term_buf)
                            .map_err(|e| internal_err(format!("decode term ord failed: {e}")))?;
                        let res = if ok {
                            if allowed_kw_bytes
                                .is_some_and(|ab| !ab.contains(sb.term_buf.as_slice()))
                            {
                                None
                            } else {
                                let s = String::from_utf8_lossy(&sb.term_buf);
                                if filters.accepts(&s) {
                                    let bk = BucketKey::String(s.into_owned());
                                    if allowed_set.is_some_and(|allowed| {
                                        !allowed.contains(&EqBucketKey(bk.clone()))
                                    }) {
                                        None
                                    } else {
                                        Some(intern_key(interned_keys, key_to_id, bk))
                                    }
                                } else {
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        if let Some(dense) = seg_ord_dense.as_deref_mut()
                            && let Some(slot_entry) = dense.get_mut(seg_ord as usize)
                        {
                            *slot_entry = res.unwrap_or(REJECTED_KEY);
                        } else {
                            seg_ord_map.insert(seg_ord, res);
                        }
                        Ok(res)
                    };
                    if !is_mv {
                        if let Some(b) = view.ensure_ord_sv(*slot, bufs)? {
                            let presence = b.presence;
                            let ords = b.vals;
                            for (&rel, &p) in rels.iter().zip(parent_ords) {
                                let r = rel as usize;
                                if present(&presence, r) {
                                    if let Some(kid) = resolve_ord(
                                        ords[r],
                                        bufs,
                                        interned_keys,
                                        key_to_id,
                                        seg_ord_map,
                                        seg_ord_dense,
                                    )? {
                                        emit_key_id(rel, p, kid)?;
                                    }
                                } else if let Some(mk) = missing_key_id {
                                    emit_key_id(rel, p, mk)?;
                                }
                            }
                        }
                    } else if let Some(mv) = view.ensure_ord_mv(*slot, bufs)? {
                        let mv_owned: Vec<Vec<u32>> = rels
                            .iter()
                            .map(|&rel| mv.slice(rel as usize).to_vec())
                            .collect();
                        for ((&rel, &p), ords) in rels.iter().zip(parent_ords).zip(&mv_owned) {
                            if ords.is_empty() {
                                if let Some(mk) = missing_key_id {
                                    emit_key_id(rel, p, mk)?;
                                }
                            } else {
                                for &so in ords {
                                    if let Some(kid) = resolve_ord(
                                        so,
                                        bufs,
                                        interned_keys,
                                        key_to_id,
                                        seg_ord_map,
                                        seg_ord_dense,
                                    )? {
                                        emit_key_id(rel, p, kid)?;
                                    }
                                }
                            }
                        }
                    }
                }
                Some(kind) => {
                    let df = date_format.as_deref();
                    let make_key = |v_f64: Option<f64>,
                                    v_i64: Option<i64>,
                                    v_u64: Option<u64>,
                                    v_b: Option<bool>|
                     -> Option<BucketKey> {
                        match kind {
                            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                Some(BucketKey::Integer(v_i64?))
                            }
                            ColumnKind::NumericU64 => Some(BucketKey::Unsigned(v_u64?)),
                            ColumnKind::NumericF64 => Some(BucketKey::Float(v_f64?)),
                            ColumnKind::Boolean => Some(BucketKey::Bool(v_b?)),
                            ColumnKind::SortedKeyword => None,
                        }
                    };
                    let accepts_bk = |bk: &BucketKey| -> bool {
                        match bk {
                            BucketKey::Integer(v) if kind == ColumnKind::Boolean => {
                                let text = if *v != 0 { "true" } else { "false" };
                                filters.accepts_long(*v, text)
                            }
                            BucketKey::Integer(v) if kind == ColumnKind::DateMillis => {
                                let text = crate::terms::key_text(bk, kind, df)
                                    .unwrap_or_else(|| v.to_string());
                                filters.accepts_long(*v, &text)
                            }
                            BucketKey::Integer(v) => filters.accepts_long(*v, &v.to_string()),
                            _ => filters.accepts(&bk.as_filter_string()),
                        }
                    };
                    if !is_mv {
                        match kind {
                            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                if let Some(b) = view.ensure_i64_sv(*slot, bufs)? {
                                    let presence = b.presence;
                                    let vals = b.vals;
                                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                                        let r = rel as usize;
                                        if present(&presence, r) {
                                            let bk = BucketKey::Integer(vals[r]);
                                            if accepts_bk(&bk)
                                                && allowed_set.is_none_or(|a| {
                                                    a.contains(&EqBucketKey(bk.clone()))
                                                })
                                            {
                                                let kid = intern_key(interned_keys, key_to_id, bk);
                                                emit_key_id(rel, p, kid)?;
                                            }
                                        } else if let Some(mk) = missing_key_id {
                                            emit_key_id(rel, p, mk)?;
                                        }
                                    }
                                }
                            }
                            ColumnKind::NumericU64 => {
                                if let Some(b) = view.ensure_u64_sv(*slot, bufs)? {
                                    let presence = b.presence;
                                    let vals = b.vals;
                                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                                        let r = rel as usize;
                                        if present(&presence, r) {
                                            let bk = BucketKey::Unsigned(vals[r]);
                                            if accepts_bk(&bk)
                                                && allowed_set.is_none_or(|a| {
                                                    a.contains(&EqBucketKey(bk.clone()))
                                                })
                                            {
                                                let kid = intern_key(interned_keys, key_to_id, bk);
                                                emit_key_id(rel, p, kid)?;
                                            }
                                        } else if let Some(mk) = missing_key_id {
                                            emit_key_id(rel, p, mk)?;
                                        }
                                    }
                                }
                            }
                            ColumnKind::NumericF64 => {
                                if let Some(b) = view.ensure_f64_sv(*slot, bufs)? {
                                    let presence = b.presence;
                                    let vals = b.vals;
                                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                                        let r = rel as usize;
                                        if present(&presence, r) {
                                            if let Some(bk) =
                                                make_key(Some(vals[r]), None, None, None)
                                                && accepts_bk(&bk)
                                                && allowed_set.is_none_or(|a| {
                                                    a.contains(&EqBucketKey(bk.clone()))
                                                })
                                            {
                                                let kid = intern_key(interned_keys, key_to_id, bk);
                                                emit_key_id(rel, p, kid)?;
                                            }
                                        } else if let Some(mk) = missing_key_id {
                                            emit_key_id(rel, p, mk)?;
                                        }
                                    }
                                }
                            }
                            ColumnKind::Boolean => {
                                if let Some(b) = view.ensure_bool_sv(*slot, bufs)? {
                                    let presence = b.presence;
                                    let vals = b.vals;
                                    for (&rel, &p) in rels.iter().zip(parent_ords) {
                                        let r = rel as usize;
                                        if present(&presence, r) {
                                            let bk = BucketKey::Integer(i64::from(vals[r]));
                                            if accepts_bk(&bk)
                                                && allowed_set.is_none_or(|a| {
                                                    a.contains(&EqBucketKey(bk.clone()))
                                                })
                                            {
                                                let kid = intern_key(interned_keys, key_to_id, bk);
                                                emit_key_id(rel, p, kid)?;
                                            }
                                        } else if let Some(mk) = missing_key_id {
                                            emit_key_id(rel, p, mk)?;
                                        }
                                    }
                                }
                            }
                            ColumnKind::SortedKeyword => {}
                        }
                    } else if kind == ColumnKind::NumericF64
                        && let Some(mv) = view.ensure_f64_mv(*slot, bufs)?
                    {
                        let mv_owned: Vec<Vec<f64>> = rels
                            .iter()
                            .map(|&rel| mv.slice(rel as usize).to_vec())
                            .collect();
                        for ((&rel, &p), vals) in rels.iter().zip(parent_ords).zip(&mv_owned) {
                            if vals.is_empty() {
                                if let Some(mk) = missing_key_id {
                                    emit_key_id(rel, p, mk)?;
                                }
                            } else {
                                for &v in vals {
                                    let bk = BucketKey::Float(v);
                                    if accepts_bk(&bk)
                                        && allowed_set
                                            .is_none_or(|a| a.contains(&EqBucketKey(bk.clone())))
                                    {
                                        let kid = intern_key(interned_keys, key_to_id, bk);
                                        emit_key_id(rel, p, kid)?;
                                    }
                                }
                            }
                        }
                    } else if let Some(mv) = view.ensure_i64_mv(*slot, bufs)? {
                        let mv_owned: Vec<Vec<i64>> = rels
                            .iter()
                            .map(|&rel| mv.slice(rel as usize).to_vec())
                            .collect();
                        for ((&rel, &p), vals) in rels.iter().zip(parent_ords).zip(&mv_owned) {
                            if vals.is_empty() {
                                if let Some(mk) = missing_key_id {
                                    emit_key_id(rel, p, mk)?;
                                }
                            } else {
                                for &v in vals {
                                    let bk = match kind {
                                        ColumnKind::NumericU64 => BucketKey::Unsigned(v as u64),
                                        ColumnKind::Boolean => {
                                            BucketKey::Integer(i64::from(v != 0))
                                        }
                                        _ => BucketKey::Integer(v),
                                    };
                                    if accepts_bk(&bk)
                                        && allowed_set
                                            .is_none_or(|a| a.contains(&EqBucketKey(bk.clone())))
                                    {
                                        let kid = intern_key(interned_keys, key_to_id, bk);
                                        emit_key_id(rel, p, kid)?;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            flush_children(
                children, seg_idx, segment, sec, ctx, view, bufs, out_rels, out_ords, tracker,
            )?;
        }
    }
    Ok(())
}

#[inline]
fn intern_key(
    interned_keys: &mut Vec<BucketKey>,
    key_to_id: &mut HashMap<EqBucketKey, u32>,
    key: BucketKey,
) -> u32 {
    let ek = EqBucketKey(key.clone());
    if let Some(&id) = key_to_id.get(&ek) {
        return id;
    }
    let id = interned_keys.len() as u32;
    interned_keys.push(key);
    key_to_id.insert(ek, id);
    id
}

#[inline]
fn hash_numeric_cached(bufs: &[SlotBuffers], slot: usize, kind: ColumnKind, rel: usize) -> u64 {
    match kind {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            hash64(&bufs[slot].i64_sv.as_deref().expect("loaded").vals[rel].to_le_bytes())
        }
        ColumnKind::NumericU64 => {
            let v = bufs[slot].u64_sv.as_deref().expect("loaded").vals[rel];
            hash64(&(v as f64).to_bits().to_le_bytes())
        }
        ColumnKind::NumericF64 => {
            let f = bufs[slot].f64_sv.as_deref().expect("loaded").vals[rel];
            hash64(&f.to_bits().to_le_bytes())
        }
        ColumnKind::Boolean => {
            let b = bufs[slot].bool_sv.as_deref().expect("loaded").vals[rel];
            hash64(&[u8::from(b)])
        }
        ColumnKind::SortedKeyword => unreachable!(),
    }
}

// ================================================================================================
// Finalization
// ================================================================================================

fn finalize_children(
    children: &mut [NodeState],
    parent_ord: Option<u32>,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    out: &mut BTreeMap<String, AggResult>,
) -> QuorixResult<()> {
    for child in children.iter_mut() {
        if let NodeState::Fallback { sub_aggs, docs, .. } = child {
            let sub_res = if let Some(po) = parent_ord
                && let Some(per_seg) = docs.remove(&po)
            {
                let mut cursors: Vec<crate::parallel::MonotonicDocCursor<'_>> = per_seg
                    .iter()
                    .map(|d| crate::parallel::MonotonicDocCursor::new(d))
                    .collect();
                execute_aggs_inner(
                    sub_aggs,
                    segments,
                    sec,
                    ctx.without_one_pass(),
                    None,
                    |s, b, m| {
                        if let Some(c) = cursors.get_mut(s) {
                            c.fill_window(b, m);
                        }
                    },
                )?
            } else {
                execute_aggs_inner(
                    sub_aggs,
                    segments,
                    sec,
                    ctx.without_one_pass(),
                    None,
                    |_, _, _| {},
                )?
            };
            for (k, v) in sub_res {
                out.insert(k, v);
            }
        } else {
            let (name, res) = finalize_node(child, parent_ord, segments, sec, ctx, out)?;
            out.insert(name, res);
        }
    }
    Ok(())
}

fn finalize_node(
    node: &mut NodeState,
    parent_ord: Option<u32>,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    level_out: &mut BTreeMap<String, AggResult>,
) -> QuorixResult<(String, AggResult)> {
    match node {
        NodeState::Avg {
            name,
            spec,
            render,
            sums,
            deltas,
            counts,
            ..
        } => {
            let (count, sum, delta) = match parent_ord {
                Some(po) if (po as usize) < counts.len() => {
                    let i = po as usize;
                    (counts[i], sums[i], deltas[i])
                }
                _ => (0, 0.0, 0.0),
            };
            let value = (count > 0).then(|| sum / (count as f64));
            let value_as_string = format_metric_value(value, spec.format.as_deref(), render);
            if let Some(run) = ctx.partial() {
                run.keep(
                    name,
                    MetricState::Numbers {
                        count,
                        values: vec![sum, delta],
                    },
                    level_out,
                )?;
            }
            Ok((
                name.clone(),
                AggResult::Metric(MetricResult::Single {
                    value,
                    value_as_string,
                }),
            ))
        }
        NodeState::Sum {
            name,
            spec,
            render,
            sums,
            deltas,
            ..
        } => {
            let (sum, delta) = match parent_ord {
                Some(po) if (po as usize) < sums.len() => (sums[po as usize], deltas[po as usize]),
                _ => (0.0, 0.0),
            };
            let value = Some(sum);
            let value_as_string = format_metric_value(value, spec.format.as_deref(), render);
            if let Some(run) = ctx.partial() {
                run.keep(
                    name,
                    MetricState::Numbers {
                        count: 0,
                        values: vec![sum, delta],
                    },
                    level_out,
                )?;
            }
            Ok((
                name.clone(),
                AggResult::Metric(MetricResult::Single {
                    value,
                    value_as_string,
                }),
            ))
        }
        NodeState::Min {
            name,
            spec,
            render,
            mins,
            counts,
            ..
        } => {
            let (count, min_v) = match parent_ord {
                Some(po) if (po as usize) < counts.len() && counts[po as usize] > 0 => {
                    (counts[po as usize], mins[po as usize])
                }
                _ => (0, f64::INFINITY),
            };
            let value = (count > 0).then_some(min_v);
            let value_as_string = format_metric_value(value, spec.format.as_deref(), render);
            if let Some(run) = ctx.partial() {
                run.keep(
                    name,
                    MetricState::Numbers {
                        count,
                        values: vec![min_v],
                    },
                    level_out,
                )?;
            }
            Ok((
                name.clone(),
                AggResult::Metric(MetricResult::Single {
                    value,
                    value_as_string,
                }),
            ))
        }
        NodeState::Max {
            name,
            spec,
            render,
            maxs,
            counts,
            ..
        } => {
            let (count, max_v) = match parent_ord {
                Some(po) if (po as usize) < counts.len() && counts[po as usize] > 0 => {
                    (counts[po as usize], maxs[po as usize])
                }
                _ => (0, f64::NEG_INFINITY),
            };
            let value = (count > 0).then_some(max_v);
            let value_as_string = format_metric_value(value, spec.format.as_deref(), render);
            if let Some(run) = ctx.partial() {
                run.keep(
                    name,
                    MetricState::Numbers {
                        count,
                        values: vec![max_v],
                    },
                    level_out,
                )?;
            }
            Ok((
                name.clone(),
                AggResult::Metric(MetricResult::Single {
                    value,
                    value_as_string,
                }),
            ))
        }
        NodeState::ValueCount { name, counts, .. } => {
            let count = parent_ord
                .and_then(|po| counts.get(po as usize).copied())
                .unwrap_or(0);
            if let Some(run) = ctx.partial() {
                run.keep(
                    name,
                    MetricState::Numbers {
                        count,
                        values: Vec::new(),
                    },
                    level_out,
                )?;
            }
            Ok((
                name.clone(),
                AggResult::Metric(MetricResult::ValueCount { value: count }),
            ))
        }
        NodeState::Stats {
            name,
            spec,
            render,
            sums,
            deltas,
            mins,
            maxs,
            counts,
            ..
        } => {
            let (count, sum, delta, min_v, max_v) = match parent_ord {
                Some(po) if (po as usize) < counts.len() && counts[po as usize] > 0 => {
                    let i = po as usize;
                    (counts[i], sums[i], deltas[i], mins[i], maxs[i])
                }
                _ => (0, 0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY),
            };
            let min = (count > 0).then_some(min_v);
            let max = (count > 0).then_some(max_v);
            let avg = (count > 0).then(|| sum / (count as f64));
            let fmt = spec.format.as_deref();
            if let Some(run) = ctx.partial() {
                run.keep(
                    name,
                    MetricState::Numbers {
                        count,
                        values: vec![sum, delta, min_v, max_v],
                    },
                    level_out,
                )?;
            }
            Ok((
                name.clone(),
                AggResult::Metric(MetricResult::Stats {
                    count,
                    min,
                    max,
                    avg,
                    sum,
                    min_as_string: format_stats_value(min, fmt, render),
                    max_as_string: format_stats_value(max, fmt, render),
                    avg_as_string: format_stats_value(avg, fmt, render),
                    // Without a value only a `format` of the request writes the zero.
                    sum_as_string: if count > 0 {
                        format_stats_value(Some(sum), fmt, render)
                    } else {
                        crate::ast::format_optional_value(Some(0.0), fmt).map(AsString::from)
                    },
                }),
            ))
        }
        NodeState::Cardinality { name, hlls, .. } => {
            let (value, state) = match parent_ord.and_then(|po| hlls.remove(&po)) {
                Some(mut hll) => {
                    let v = hll.finalize_estimate();
                    (v, hll.into_state())
                }
                None => (0, MetricState::Hashes(Vec::new())),
            };
            if let Some(run) = ctx.partial() {
                run.keep(name, state, level_out)?;
            }
            Ok((
                name.clone(),
                AggResult::Metric(MetricResult::Cardinality { value }),
            ))
        }
        NodeState::Percentiles {
            name,
            spec,
            render,
            sketches,
            ..
        } => {
            let (res, state) = match parent_ord.and_then(|po| sketches.remove(&po)) {
                Some(st) => st.finalize_result(render),
                None => {
                    let empty = LazyPctState::new(spec.clone(), 0);
                    empty.finalize_result(render)
                }
            };
            if let Some(run) = ctx.partial() {
                run.keep(name, state, level_out)?;
            }
            Ok((name.clone(), AggResult::Metric(res)))
        }
        NodeState::TopHits {
            name,
            spec,
            collectors,
            ..
        } => {
            let mut tracker = AggMemoryTracker::new(ctx.breaker());
            let col = match parent_ord.and_then(|po| collectors.remove(&po)) {
                Some(c) => *c,
                None => TopHitsCollector::new(spec.clone(), &mut tracker)?,
            };
            let keys = ctx.partial().map(|_| col.ranked_keys());
            let res = col.finalize_sync(segments, sec)?;
            if let (Some(run), Some(keys)) = (ctx.partial(), keys) {
                let state = MetricState::Rows {
                    total: res.hits.total.value,
                    max_score: res.hits.max_score,
                    rows: rows_of_hits(keys, &res),
                };
                run.keep(name, state, level_out)?;
            }
            Ok((
                name.clone(),
                AggResult::Metric(MetricResult::TopHits(Box::new(res))),
            ))
        }
        NodeState::DateHistogram {
            name,
            spec,
            tz,
            offset_ms,
            fmt,
            ext_bounds_ms,
            fixed_utc_ms,
            step,
            order,
            children_by_parent,
            doc_counts,
            children,
            ..
        } => {
            let entries = parent_ord
                .and_then(|po| children_by_parent.remove(&po))
                .unwrap_or_default();
            let mut key_map: HashMap<i64, (u64, u32)> = HashMap::with_capacity(entries.len());
            let mut min_key: Option<i64> = None;
            let mut max_key: Option<i64> = None;
            for (k, cord) in entries {
                let cnt = doc_counts[cord as usize];
                key_map.insert(k, (cnt, cord));
                min_key = Some(min_key.map_or(k, |m| m.min(k)));
                max_key = Some(max_key.map_or(k, |m| m.max(k)));
            }
            if let Some((emin, emax)) = *ext_bounds_ms {
                if emin != i64::MIN {
                    let kmin = if let Some(iv) = *fixed_utc_ms {
                        emin.div_euclid(iv)
                            .saturating_mul(iv)
                            .saturating_add(*offset_ms)
                    } else if let Some(ref st) = *step {
                        st.floor(emin, tz)?.saturating_add(*offset_ms)
                    } else {
                        emin
                    };
                    min_key = Some(min_key.map_or(kmin, |m| m.min(kmin)));
                }
                if emax != i64::MAX {
                    let kmax = if let Some(iv) = *fixed_utc_ms {
                        emax.div_euclid(iv)
                            .saturating_mul(iv)
                            .saturating_add(*offset_ms)
                    } else if let Some(ref st) = *step {
                        st.floor(emax, tz)?.saturating_add(*offset_ms)
                    } else {
                        emax
                    };
                    max_key = Some(max_key.map_or(kmax, |m| m.max(kmax)));
                }
            }
            let Some((lo_k, hi_k)) = min_key.zip(max_key) else {
                return Ok((
                    name.clone(),
                    AggResult::DateHistogram(empty_date_histogram_result(spec.keyed)),
                ));
            };
            let mut raw: Vec<(i64, u64, Option<u32>)> = Vec::new();
            if spec.min_doc_count == 0 && lo_k <= hi_k && ctx.partial().is_none() {
                let limit = ctx.max_buckets();
                if let Some(iv) = *fixed_utc_ms {
                    let lo_b = lo_k.wrapping_sub(*offset_ms).div_euclid(iv);
                    let hi_b = hi_k.wrapping_sub(*offset_ms).div_euclid(iv);
                    let span = i128::from(hi_b) - i128::from(lo_b) + 1;
                    check_empty_bucket_span(0, span, &ctx)?;
                    for b in lo_b..=hi_b {
                        let k = b.saturating_mul(iv).saturating_add(*offset_ms);
                        match key_map.get(&k) {
                            Some(&(cnt, cord)) => raw.push((k, cnt, Some(cord))),
                            None => raw.push((k, 0, None)),
                        }
                    }
                } else if let Some(ref st) = *step {
                    let mut cur = lo_k;
                    let mut epoch = 0_u64;
                    while cur <= hi_k {
                        if epoch >= limit {
                            return Err(too_many_buckets_error(limit, limit.saturating_add(1)));
                        }
                        match key_map.get(&cur) {
                            Some(&(cnt, cord)) => raw.push((cur, cnt, Some(cord))),
                            None => raw.push((cur, 0, None)),
                        }
                        epoch += 1;
                        let next = st
                            .next(cur.wrapping_sub(*offset_ms), tz)?
                            .saturating_add(*offset_ms);
                        if next <= cur {
                            break;
                        }
                        cur = next;
                    }
                }
            } else {
                for (k, (cnt, cord)) in key_map {
                    if cnt >= spec.min_doc_count {
                        raw.push((k, cnt, Some(cord)));
                    }
                }
                raw.sort_by_key(|&(k, _, _)| k);
            }
            let fmt_first = first_date_format(fmt.as_deref());
            let mut buckets = Vec::with_capacity(raw.len());
            for (k, doc_count, cord_opt) in raw {
                let mut sub_aggs = BTreeMap::new();
                finalize_children(children, cord_opt, segments, sec, ctx, &mut sub_aggs)?;
                buckets.push(DateHistogramBucket {
                    key_as_string: format_epoch_millis_with_format(k, tz, fmt_first),
                    key: k,
                    doc_count,
                    sub_aggs,
                });
            }
            order.sort(&mut buckets);
            let res = if spec.keyed {
                let mut keyed_map = indexmap::IndexMap::with_capacity(buckets.len());
                for b in buckets {
                    keyed_map.insert(b.key_as_string.clone(), b);
                }
                DateHistogramResult::Keyed { buckets: keyed_map }
            } else {
                DateHistogramResult::Unkeyed { buckets }
            };
            Ok((name.clone(), AggResult::DateHistogram(res)))
        }
        NodeState::Histogram {
            name,
            spec,
            interval,
            offset,
            date_keys,
            bool_keys,
            order,
            children_by_parent,
            doc_counts,
            children,
            ..
        } => {
            let entries = parent_ord
                .and_then(|po| children_by_parent.remove(&po))
                .unwrap_or_default();
            let mut key_map: HashMap<i64, (u64, u32)> = HashMap::with_capacity(entries.len());
            let mut min_idx: Option<i64> = None;
            let mut max_idx: Option<i64> = None;
            for (b, cord) in entries {
                let cnt = doc_counts[cord as usize];
                key_map.insert(b, (cnt, cord));
                min_idx = Some(min_idx.map_or(b, |m| m.min(b)));
                max_idx = Some(max_idx.map_or(b, |m| m.max(b)));
            }
            if let Some(ref eb) = spec.extended_bounds {
                if eb.min.is_finite() {
                    let b = numeric_bucket_index(eb.min, *interval, *offset);
                    min_idx = Some(min_idx.map_or(b, |m| m.min(b)));
                }
                if eb.max.is_finite() {
                    let b = numeric_bucket_index(eb.max, *interval, *offset);
                    max_idx = Some(max_idx.map_or(b, |m| m.max(b)));
                }
            }
            let mut raw: Vec<(i64, u64, Option<u32>)> = Vec::new();
            if let Some((lo, hi)) = min_idx.zip(max_idx) {
                if spec.min_doc_count == 0 && lo <= hi && ctx.partial().is_none() {
                    let span = i128::from(hi) - i128::from(lo) + 1;
                    check_empty_bucket_span(0, span, &ctx)?;
                    for b in lo..=hi {
                        match key_map.get(&b) {
                            Some(&(cnt, cord)) => raw.push((b, cnt, Some(cord))),
                            None => raw.push((b, 0, None)),
                        }
                    }
                } else {
                    for (b, (cnt, cord)) in key_map {
                        if cnt >= spec.min_doc_count {
                            raw.push((b, cnt, Some(cord)));
                        }
                    }
                    raw.sort_by_key(|&(b, _, _)| b);
                }
            }
            let mut buckets = Vec::with_capacity(raw.len());
            for (b, doc_count, cord_opt) in raw {
                let key = numeric_bucket_key(b, *interval, *offset);
                let mut sub_aggs = BTreeMap::new();
                finalize_children(children, cord_opt, segments, sec, ctx, &mut sub_aggs)?;
                buckets.push(HistogramBucket {
                    key,
                    key_as_string: if *bool_keys {
                        Some((key != 0.0).to_string())
                    } else if *date_keys {
                        Some(format_epoch_millis_with_format(
                            key as i64,
                            &TimeZone::UTC,
                            None,
                        ))
                    } else {
                        None
                    },
                    doc_count,
                    sub_aggs,
                });
            }
            order.sort(&mut buckets);
            let res = if spec.keyed {
                let mut keyed_map = indexmap::IndexMap::with_capacity(buckets.len());
                for b in buckets {
                    let k = b
                        .key_as_string
                        .clone()
                        .unwrap_or_else(|| crate::ast::format_percentile_key(b.key));
                    keyed_map.insert(k, b);
                }
                HistogramResult::Keyed { buckets: keyed_map }
            } else {
                HistogramResult::Unkeyed { buckets }
            };
            Ok((name.clone(), AggResult::Histogram(res)))
        }
        NodeState::Range {
            name,
            spec,
            sorted_ranges,
            ord_map,
            doc_counts,
            children,
            ..
        } => {
            let mut out = Vec::with_capacity(sorted_ranges.len());
            for (i, entry) in sorted_ranges.iter().enumerate() {
                let key_str = entry
                    .key
                    .clone()
                    .unwrap_or_else(|| default_numeric_range_key(entry.from, entry.to));
                let cord_opt = parent_ord.and_then(|po| ord_map.get(&(po, i)).copied());
                let doc_count = cord_opt.map_or(0, |o| doc_counts[o as usize]);
                let mut sub_aggs = BTreeMap::new();
                finalize_children(children, cord_opt, segments, sec, ctx, &mut sub_aggs)?;
                out.push((
                    key_str.clone(),
                    RangeBucket {
                        key: if spec.keyed { None } else { Some(key_str) },
                        from: entry.from,
                        from_as_string: None,
                        to: entry.to,
                        to_as_string: None,
                        doc_count,
                        sub_aggs,
                    },
                ));
            }
            let res = if spec.keyed {
                let mut map = indexmap::IndexMap::new();
                for (k, b) in out {
                    map.insert(k, b);
                }
                RangeResult::Keyed { buckets: map }
            } else {
                RangeResult::Unkeyed {
                    buckets: out.into_iter().map(|(_, b)| b).collect(),
                }
            };
            Ok((name.clone(), AggResult::Range(res)))
        }
        NodeState::DateRange {
            name,
            spec,
            compiled,
            ord_map,
            doc_counts,
            children,
            ..
        } => {
            let mut out = Vec::with_capacity(compiled.len());
            for (i, r) in compiled.iter().enumerate() {
                let cord_opt = parent_ord.and_then(|po| ord_map.get(&(po, i)).copied());
                let doc_count = cord_opt.map_or(0, |o| doc_counts[o as usize]);
                let mut sub_aggs = BTreeMap::new();
                finalize_children(children, cord_opt, segments, sec, ctx, &mut sub_aggs)?;
                out.push((
                    r.key.clone(),
                    DateRangeBucket {
                        key: if spec.keyed {
                            None
                        } else {
                            Some(r.key.clone())
                        },
                        from: r.from,
                        from_as_string: r.from_as_string.clone(),
                        to: r.to,
                        to_as_string: r.to_as_string.clone(),
                        doc_count,
                        sub_aggs,
                    },
                ));
            }
            let res = if spec.keyed {
                let mut map = indexmap::IndexMap::new();
                for (k, b) in out {
                    map.insert(k, b);
                }
                DateRangeResult::Keyed { buckets: map }
            } else {
                DateRangeResult::Unkeyed {
                    buckets: out.into_iter().map(|(_, b)| b).collect(),
                }
            };
            Ok((name.clone(), AggResult::DateRange(res)))
        }
        NodeState::Filters {
            name,
            spec,
            keys,
            ord_map,
            doc_counts,
            children,
            ..
        } => {
            let n = keys.len();
            let other_res = if spec.other_bucket {
                let cord_opt = parent_ord.and_then(|po| ord_map.get(&(po, n)).copied());
                let doc_count = cord_opt.map_or(0, |o| doc_counts[o as usize]);
                let mut sub_aggs = BTreeMap::new();
                finalize_children(children, cord_opt, segments, sec, ctx, &mut sub_aggs)?;
                Some(SingleBucketResult {
                    doc_count,
                    sub_aggs,
                })
            } else {
                None
            };
            let res = match &spec.filters {
                FiltersInput::Keyed(_) => {
                    let mut buckets = indexmap::IndexMap::new();
                    for (i, k_opt) in keys.iter().enumerate() {
                        let cord_opt = parent_ord.and_then(|po| ord_map.get(&(po, i)).copied());
                        let doc_count = cord_opt.map_or(0, |o| doc_counts[o as usize]);
                        let mut sub_aggs = BTreeMap::new();
                        finalize_children(children, cord_opt, segments, sec, ctx, &mut sub_aggs)?;
                        if let Some(k) = k_opt {
                            buckets.insert(
                                k.clone(),
                                SingleBucketResult {
                                    doc_count,
                                    sub_aggs,
                                },
                            );
                        }
                    }
                    if let Some(other) = other_res {
                        let ok = spec
                            .other_bucket_key
                            .clone()
                            .unwrap_or_else(|| DEFAULT_FILTERS_OTHER_BUCKET_KEY.to_owned());
                        buckets.insert(ok, other);
                    }
                    FiltersResult::Keyed { buckets }
                }
                FiltersInput::Anonymous(_) => {
                    let mut buckets = Vec::with_capacity(n + usize::from(spec.other_bucket));
                    for i in 0..n {
                        let cord_opt = parent_ord.and_then(|po| ord_map.get(&(po, i)).copied());
                        let doc_count = cord_opt.map_or(0, |o| doc_counts[o as usize]);
                        let mut sub_aggs = BTreeMap::new();
                        finalize_children(children, cord_opt, segments, sec, ctx, &mut sub_aggs)?;
                        buckets.push(SingleBucketResult {
                            doc_count,
                            sub_aggs,
                        });
                    }
                    if let Some(other) = other_res {
                        buckets.push(other);
                    }
                    FiltersResult::Anonymous { buckets }
                }
            };
            Ok((name.clone(), AggResult::Filters(res)))
        }
        NodeState::Terms {
            name,
            spec,
            col_kind,
            date_format,
            filters,
            allow_zero,
            min_doc_count,
            value_type,
            interned_keys,
            children_by_parent,
            doc_counts,
            preselected,
            children,
            ..
        } => {
            if let Some((mut res, _, _)) = preselected.take() {
                let mut key_to_cord: HashMap<EqBucketKey, u32> = HashMap::new();
                if let Some(po) = parent_ord
                    && let Some(entries) = children_by_parent.remove(&po)
                {
                    for (kid, cord) in entries {
                        key_to_cord.insert(EqBucketKey(interned_keys[kid as usize].clone()), cord);
                    }
                }
                for b in &mut res.buckets {
                    let cord_opt = key_to_cord.get(&EqBucketKey(b.key.clone())).copied();
                    finalize_children(children, cord_opt, segments, sec, ctx, &mut b.sub_aggs)?;
                }
                crate::term_filters::apply_value_type(&mut res, value_type.as_deref());
                return Ok((name.clone(), AggResult::Terms(res)));
            }
            let entries = parent_ord
                .and_then(|po| children_by_parent.remove(&po))
                .unwrap_or_default();
            let shard_min = spec.shard_min_doc_count.unwrap_or(0).min(*min_doc_count);
            let key_ordered = *min_doc_count > 1
                && spec
                    .order
                    .first()
                    .is_some_and(|c| matches!(c.key, crate::ast::TermsOrderKey::Key));
            let sub_ordered = has_sub_agg_order(spec) && !children.is_empty();
            let mut seen_keys: HashSet<EqBucketKey> = HashSet::new();
            let mut sent = 0_usize;
            let mut candidates: Vec<(TermsBucket, Option<u32>)> = Vec::with_capacity(entries.len());
            for (kid, cord) in entries {
                let doc_count = doc_counts[cord as usize];
                let key = interned_keys[kid as usize].clone();
                if *allow_zero && spec.min_doc_count == 0 {
                    seen_keys.insert(EqBucketKey(key.clone()));
                }
                if doc_count >= shard_min {
                    sent += 1;
                }
                if !key_ordered && doc_count < *min_doc_count {
                    continue;
                }
                let key_as_string =
                    col_kind.and_then(|k| crate::terms::key_text(&key, k, date_format.as_deref()));
                candidates.push((
                    TermsBucket {
                        key,
                        key_as_string,
                        doc_count,
                        doc_count_error_upper_bound: spec.show_term_doc_count_error.then_some(0),
                        sub_aggs: BTreeMap::new(),
                    },
                    Some(cord),
                ));
            }
            // Synthesize zero-count entries for `min_doc_count: 0` (keyword and numeric, including
            // partial runs so shard merges retain zero-count terms).
            if *allow_zero && spec.min_doc_count == 0 {
                if *col_kind == Some(ColumnKind::SortedKeyword) {
                    let mut term_buf = Vec::new();
                    for segment in segments {
                        if let Some(dv) = segment
                            .field_id_by_name(&spec.field, sec)
                            .and_then(|fid| segment.agg_doc_values(fid, sec))
                            && let Ok(Some(tc)) = dv.term_count()
                        {
                            for ord in 0..tc {
                                if ord & 1023 == 0
                                    && let Some(cancel) = ctx.cancel()
                                {
                                    cancel.check()?;
                                }
                                term_buf.clear();
                                let ok =
                                    dv.decode_dict_ord_into(ord, &mut term_buf).map_err(|e| {
                                        internal_err(format!("decode dict term failed: {e}"))
                                    })?;
                                if ok {
                                    let s = String::from_utf8_lossy(&term_buf);
                                    if !filters.accepts(&s) {
                                        continue;
                                    }
                                    let bk = BucketKey::String(s.into_owned());
                                    if seen_keys.insert(EqBucketKey(bk.clone())) {
                                        if shard_min == 0 {
                                            sent += 1;
                                        }
                                        candidates.push((
                                            TermsBucket {
                                                key: bk,
                                                key_as_string: None,
                                                doc_count: 0,
                                                doc_count_error_upper_bound: spec
                                                    .show_term_doc_count_error
                                                    .then_some(0),
                                                sub_aggs: BTreeMap::new(),
                                            },
                                            None,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                } else if let Some(kind) = *col_kind {
                    let df = date_format.as_deref();
                    for segment in segments {
                        crate::terms::for_each_uncounted_numeric_key(
                            segment.as_ref(),
                            &spec.field,
                            sec,
                            |bk| {
                                let accepted = match &bk {
                                    BucketKey::Integer(v) if kind == ColumnKind::Boolean => {
                                        let text = if *v != 0 { "true" } else { "false" };
                                        filters.accepts_long(*v, text)
                                    }
                                    BucketKey::Integer(v) if kind == ColumnKind::DateMillis => {
                                        let text = crate::terms::key_text(&bk, kind, df)
                                            .unwrap_or_else(|| v.to_string());
                                        filters.accepts_long(*v, &text)
                                    }
                                    BucketKey::Integer(v) => {
                                        filters.accepts_long(*v, &v.to_string())
                                    }
                                    _ => filters.accepts(&bk.as_filter_string()),
                                };
                                if accepted && seen_keys.insert(EqBucketKey(bk.clone())) {
                                    if shard_min == 0 {
                                        sent += 1;
                                    }
                                    let key_as_string = crate::terms::key_text(&bk, kind, df);
                                    candidates.push((
                                        TermsBucket {
                                            key: bk,
                                            key_as_string,
                                            doc_count: 0,
                                            doc_count_error_upper_bound: spec
                                                .show_term_doc_count_error
                                                .then_some(0),
                                            sub_aggs: BTreeMap::new(),
                                        },
                                        None,
                                    ));
                                }
                            },
                        )?;
                    }
                }
            }
            let mut sum_other = 0_u64;
            let limit = spec.size;
            let mut finalized: Vec<TermsBucket>;
            if sub_ordered {
                for (b, cord_opt) in &mut candidates {
                    finalize_children(children, *cord_opt, segments, sec, ctx, &mut b.sub_aggs)?;
                }
                finalized = candidates.into_iter().map(|(b, _)| b).collect();
                sort_terms_buckets(&mut finalized, &spec.order);
                if finalized.len() > limit {
                    for dropped in finalized.split_off(limit) {
                        sum_other = sum_other.saturating_add(dropped.doc_count);
                    }
                }
            } else {
                candidates.sort_by(|(a, _), (b, _)| {
                    crate::terms::compare_terms_buckets(a, b, &spec.order)
                });
                if candidates.len() > limit {
                    for (dropped, _) in candidates.split_off(limit) {
                        sum_other = sum_other.saturating_add(dropped.doc_count);
                    }
                }
                if key_ordered {
                    candidates.retain(|(b, _)| b.doc_count >= *min_doc_count);
                }
                finalized = Vec::with_capacity(candidates.len());
                for (mut b, cord_opt) in candidates {
                    finalize_children(children, cord_opt, segments, sec, ctx, &mut b.sub_aggs)?;
                    finalized.push(b);
                }
            }
            let unbounded =
                crate::ast::has_unbounded_error(&spec.order, sent, spec.effective_shard_size());
            let mut res = TermsResult {
                doc_count_error_upper_bound: if unbounded {
                    crate::ast::UNBOUNDED_ERROR
                } else {
                    0
                },
                sum_other_doc_count: sum_other,
                buckets: finalized,
            };
            if unbounded {
                for b in &mut res.buckets {
                    if b.doc_count_error_upper_bound.is_some() {
                        b.doc_count_error_upper_bound = Some(crate::ast::UNBOUNDED_ERROR);
                    }
                }
            }
            crate::term_filters::apply_value_type(&mut res, value_type.as_deref());
            Ok((name.clone(), AggResult::Terms(res)))
        }
        NodeState::Fallback { .. } => unreachable!("handled in finalize_children"),
    }
}

// ================================================================================================
// Entry Point
// ================================================================================================

/// Measured crossing point for top-level keyword `terms` whose order does not depend on a
/// sub-aggregation: with `size: 10` over 100k unique keywords, single-pass re-scans for Pass 2
/// (13.28 ms vs 12.78 ms, 0.96x wall / 0.97x CPU), while at `size: 1000` single-pass wins by
/// 11.6x (100k) and 22.7x (1M). Below this size, the reference single-pass winner-doc-list path
/// runs directly.
const ONE_PASS_TOP_TERMS_KW_MIN_SIZE: usize = 32;

/// Returns `false` when a top-level root is known to be faster on the reference path.
fn should_use_one_pass_root(
    spec: &AggSpec,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> bool {
    if let AggKind::Terms(ref ts) = spec.kind
        && !has_sub_agg_order(ts)
        && ts.size < ONE_PASS_TOP_TERMS_KW_MIN_SIZE
        && matches!(
            primary_col_kind(segments, &ts.field, sec),
            Some(ColumnKind::SortedKeyword)
        )
    {
        return false;
    }
    true
}

/// Executes all top-level bucket aggregations in `tree` that have sub-aggregations and qualify
/// for single-pass batched execution, inserting their results into `out` and returning the set of
/// aggregation names handled.
///
/// Plain top-level aggregations (no sub-aggregations) and unsupported top-level aggregations are
/// skipped so they keep their existing fast paths.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_execute_one_pass(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    now_ms: i64,
    matches: Option<&MatchSource>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    out: &mut BTreeMap<String, AggResult>,
) -> QuorixResult<HashSet<String>> {
    let mut handled = HashSet::new();
    if segments.is_empty()
        || tree.is_empty()
        || !tree.iter().any(|(_, spec)| !spec.sub_aggs.is_empty())
    {
        return Ok(handled);
    }
    let mut analyzers: Option<AnalyzerRegistry> = None;
    let mut reg = FieldRegistry::default();
    let mut roots: Vec<NodeState> = Vec::new();
    let parallel_ordered_sum = {
        let total_docs: u64 = segments
            .iter()
            .map(|s| u64::from(s.effective_live_docs(sec).max_doc()))
            .sum();
        total_docs >= crate::executor::ORDERED_SUM_PARALLEL_MIN_DOCS
            && (crate::parallel::should_parallelize(segments, sec)
                || crate::parallel::should_parallelize_intra_segment(segments, sec))
    };
    for (name, spec) in tree.iter() {
        if spec.sub_aggs.is_empty() {
            continue;
        }
        if parallel_ordered_sum && has_order_sensitive_sum(spec) {
            continue;
        }
        if !should_use_one_pass_root(spec, segments, sec) {
            continue;
        }
        if let Some(mut node) = try_plan_node(
            name,
            spec,
            segments,
            sec,
            ctx,
            now_ms,
            &mut reg,
            &mut analyzers,
        )? {
            // For top-level `terms` whose order does not depend on a sub-aggregation, select the
            // exact winners first so Pass 2 allocates child state only for surviving buckets.
            if let AggKind::Terms(ref ts) = spec.kind
                && !has_sub_agg_order(ts)
                && let NodeState::Terms {
                    preselected,
                    value_type,
                    ..
                } = &mut node
            {
                let res = crate::terms::execute_terms_agg_matched(
                    ts,
                    &AggTree::new(),
                    segments,
                    sec,
                    ctx,
                    tracker,
                    fill_mask,
                    matches,
                )?;
                if res.buckets.is_empty() {
                    let mut empty_res = res;
                    crate::term_filters::apply_value_type(&mut empty_res, value_type.as_deref());
                    handled.insert(name.clone());
                    out.insert(name.clone(), AggResult::Terms(empty_res));
                    continue;
                }
                let allowed: HashSet<EqBucketKey> = res
                    .buckets
                    .iter()
                    .map(|b| EqBucketKey(b.key.clone()))
                    .collect();
                let allowed_kw_bytes: HashSet<Vec<u8>> = res
                    .buckets
                    .iter()
                    .filter_map(|b| match &b.key {
                        BucketKey::String(s) => Some(s.as_bytes().to_vec()),
                        _ => None,
                    })
                    .collect();
                *preselected = Some((res, allowed, allowed_kw_bytes));
            }
            handled.insert(name.clone());
            roots.push(node);
        }
    }
    if roots.is_empty() {
        return Ok(handled);
    }

    let mut bufs: Vec<SlotBuffers> = (0..reg.names.len())
        .map(|_| SlotBuffers::default())
        .collect();
    let mut rels: Vec<u16> = Vec::with_capacity(MICRO_BATCH_DOCS);
    let mut parent_ords: Vec<u32> = Vec::with_capacity(MICRO_BATCH_DOCS);
    let mut window_mask = SelectionMask::new_empty();

    for (seg_idx, segment) in segments.iter().enumerate() {
        let max_doc = segment.effective_live_docs(sec).max_doc();
        if max_doc == 0 {
            continue;
        }
        for sb in &mut bufs {
            sb.clear_segment_caches();
        }
        for r in &mut roots {
            r.reset_segment_caches();
        }
        let mut view = FieldView::new(&reg, segment.as_ref(), sec);
        let seg_matches = matches.map(|m| matches_or_none(m, seg_idx));
        let mut cursor = seg_matches.as_ref().map(|sm| sm.cursor());
        let mut base_doc = 0_u32;
        while base_doc < max_doc {
            if let Some(cancel) = ctx.cancel() {
                cancel.check()?;
            }
            window_mask.clear_all();
            if let Some(ref mut cur) = cursor {
                cur.fill(base_doc, max_doc, &mut window_mask);
            } else {
                fill_mask(seg_idx, base_doc, &mut window_mask);
                let rem = (max_doc - base_doc) as usize;
                if rem < MICRO_BATCH_DOCS {
                    window_mask.mask_tail(rem);
                }
            }
            if !window_mask.is_empty() {
                let (eff_mask, active) =
                    effective_mask_1024(segment.as_ref(), sec, base_doc, &window_mask);
                if active > 0 {
                    view.begin_batch(base_doc, eff_mask);
                    rels.clear();
                    parent_ords.clear();
                    for (wi, &word) in eff_mask.iter().enumerate() {
                        let mut w = word;
                        let base_rel = (wi << 6) as u16;
                        while w != 0 {
                            let bit = w.trailing_zeros() as u16;
                            w &= w - 1;
                            rels.push(base_rel + bit);
                            parent_ords.push(0);
                        }
                    }
                    for r in &mut roots {
                        collect_node(
                            r,
                            seg_idx,
                            segment.as_ref(),
                            sec,
                            ctx,
                            &view,
                            &mut bufs,
                            &rels,
                            &parent_ords,
                            tracker,
                        )?;
                    }
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
    }

    for mut root in roots {
        let (name, res) = finalize_node(&mut root, Some(0), segments, sec, ctx, out)?;
        out.insert(name, res);
    }
    Ok(handled)
}

fn has_order_sensitive_sum(spec: &AggSpec) -> bool {
    if let AggKind::Metric(m) = &spec.kind
        && matches!(
            m,
            MetricAggSpec::Sum(_)
                | MetricAggSpec::Avg(_)
                | MetricAggSpec::Stats(_)
                | MetricAggSpec::ExtendedStats(_)
                | MetricAggSpec::WeightedAvg(_)
        )
    {
        return true;
    }
    spec.sub_aggs
        .iter()
        .any(|(_, s)| has_order_sensitive_sum(s))
}
