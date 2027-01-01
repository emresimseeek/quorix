//! The last step of a search over several nodes: from the merged states to the result.

use std::collections::BTreeMap;

use quorix_common::{CircuitBreakerRegistry, QuorixResult, SecurityContext};

use quorix_index::ColumnKind;

use super::{
    Bucket, Buckets, Columns, Key, Merge, MetricState, Part, PartialAggs, Parts, child_path,
    column_name, damaged, sort_name,
};
use crate::advanced_buckets::SignificanceScorer;
use crate::ast::{
    AdjacencyMatrixResult, AggKind, AggResult, AggSpec, AggTree, AutoDateHistogramResult,
    AutoDateHistogramSpec, BucketKey, CompositeBucket, CompositeKeyValue, CompositeResult,
    CompositeSpec, DEFAULT_FILTERS_OTHER_BUCKET_KEY, DateHistogramBucket, DateHistogramResult,
    DateHistogramSpec, DateRangeResult, FiltersInput, FiltersResult, GeoDistanceResult,
    GeoGridBucket, GeoGridResult, HistogramBucket, HistogramResult, HistogramSpec, IpRangeResult,
    MetricAggSpec, MetricResult, MultiTermsBucket, MultiTermsResult, MultiTermsSpec, RangeResult,
    RareTermsResult, ScriptedMetricResult, SignificanceHeuristic, SignificantTermsBucket,
    SignificantTermsResult, SingleBucketResult, TermsAggSpec, TermsBucket, TermsOrderKey,
    TermsResult, UNBOUNDED_ERROR, VariableWidthHistogramBucket, VariableWidthHistogramResult,
    VariableWidthHistogramSpec,
};
use crate::bucket_order::BucketOrder;
use crate::metrics::Render;
use crate::pipeline::{resolve_and_execute_pipelines, strip_pipeline_sub_aggs};
use crate::term_filters::{no_mapping_to_sort, sort_fields};
use crate::terms::{compare_terms_buckets, has_sub_agg_order, key_text};
use crate::traits::{AggContext, AggMemoryTracker, DeclaredFields};
use crate::vwh::Cluster;

/// The result of `tree` over the documents of all parts that were merged into `partial`, as
/// [`execute_aggs_per_index`](crate::execute_aggs_per_index) gives it. `declared` tells the kinds
/// of the fields that no part has a column of.
pub fn finalize(
    partial: PartialAggs,
    tree: &AggTree,
    breaker: Option<&CircuitBreakerRegistry>,
    declared: Option<&DeclaredFields>,
) -> QuorixResult<BTreeMap<String, AggResult>> {
    let mut tracker = AggMemoryTracker::new(breaker);
    tracker.reserve(super::level_bytes(&partial.aggs))?;
    let mut shown = strip_pipeline_sub_aggs(tree);
    require_sort_fields(&shown, "", &partial.columns)?;
    let mut fields = DeclaredFields::new();
    name_fields(&mut shown, "", &partial.columns, declared, &mut fields);
    crate::executor::use_declared_formats(&mut shown, &fields);
    let finish = Finish {
        ctx: AggContext::new(breaker).with_declared(&fields),
        fields: &fields,
        columns: &partial.columns,
        sec: SecurityContext::unrestricted(),
    };
    let mut out = finish.level(&shown, partial.aggs, &mut tracker)?;
    resolve_and_execute_pipelines(tree, &mut out)?;
    finish.formats(&shown, &mut out)?;
    Ok(out)
}

/// A sort of `top_hits` needs a field that at least one shard maps.
fn require_sort_fields(tree: &AggTree, path: &str, columns: &Columns) -> QuorixResult<()> {
    for (name, spec) in tree.iter() {
        let path = child_path(path, name);
        for (at, sort) in sort_fields(&spec.kind).enumerate() {
            if columns.contains_key(&sort_name(&path, at, false))
                && !columns.contains_key(&sort_name(&path, at, true))
            {
                return Err(no_mapping_to_sort(&sort.field));
            }
        }
        require_sort_fields(&spec.sub_aggs, &path, columns)?;
    }
    Ok(())
}

/// The error bound of a `terms` list from `shards` shards: the terms of one shard are counted
/// exactly, but an order that says nothing about the terms left out stays without a bound.
fn shown_error(shards: u64, error: Option<u64>) -> i64 {
    match error {
        None => UNBOUNDED_ERROR,
        Some(_) if shards <= 1 => 0,
        Some(error) => i64::try_from(error).unwrap_or(i64::MAX),
    }
}

/// Gives every value source its place in the tree as the name of its field, so that `fields` can
/// tell what each one is: a script has no field, and nodes may see different ones.
fn name_fields(
    tree: &mut AggTree,
    path: &str,
    columns: &Columns,
    declared: Option<&DeclaredFields>,
    fields: &mut DeclaredFields,
) {
    for (name, spec) in &mut tree.aggs {
        let path = child_path(path, name);
        for slot in 0..super::slot_count(&spec.kind) {
            let place = column_name(&path, slot);
            let known = match columns.get(&place) {
                Some(info) => info.kind.map(|kind| (kind, info.date_format.clone())),
                None => crate::value_source::slot_field(&spec.kind, slot)
                    .and_then(|field| declared?.get(&field).cloned()),
            };
            if let Some(known) = known {
                crate::value_source::set_slot_field(&mut spec.kind, slot, &place);
                fields.insert(place, known);
            }
        }
        for source in &mut spec.value_sources {
            // The parts have done this.
            source.script = None;
            source.missing = None;
        }
        name_fields(&mut spec.sub_aggs, &path, columns, declared, fields);
    }
}

/// What a request says about its significant terms.
struct Limits<'a> {
    heuristic: &'a SignificanceHeuristic,
    min_doc_count: u64,
    size: usize,
    shard_size: Option<usize>,
    hash_order: bool,
}

fn composite_value(key: Option<BucketKey>) -> CompositeKeyValue {
    match key {
        None => CompositeKeyValue::Null,
        Some(BucketKey::String(v)) => CompositeKeyValue::String(v),
        Some(BucketKey::Bool(v)) => CompositeKeyValue::Bool(v),
        Some(BucketKey::Integer(v)) => CompositeKeyValue::Integer(v),
        Some(BucketKey::Unsigned(v)) => CompositeKeyValue::Unsigned(v),
        Some(BucketKey::Float(v)) => CompositeKeyValue::Float(v),
    }
}

/// The first and the last key.
fn ends(rows: &BTreeMap<i64, (u64, Parts)>) -> Option<(i64, i64)> {
    Some((*rows.first_key_value()?.0, *rows.last_key_value()?.0))
}

/// Builds the results level by level. No document is read here: what the parts do not have is
/// asked of the executor over no segments.
struct Finish<'a> {
    ctx: AggContext<'a>,
    fields: &'a DeclaredFields,
    columns: &'a Columns,
    sec: SecurityContext,
}

impl Finish<'_> {
    /// The results of a level, without the formats of the level itself.
    fn level(
        &self,
        tree: &AggTree,
        mut parts: Parts,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<BTreeMap<String, AggResult>> {
        let mut absent = AggTree::new();
        let mut out = BTreeMap::new();
        for (name, spec) in tree.iter() {
            match parts.remove(name) {
                Some(part) => {
                    out.insert(name.clone(), self.agg(spec, part, tracker)?);
                }
                None => {
                    absent.insert(name.clone(), spec.clone());
                }
            }
        }
        out.append(&mut self.without_documents(&absent)?);
        Ok(out)
    }

    /// The results of the sub-aggregations of a bucket.
    fn sub_aggs(
        &self,
        spec: &AggSpec,
        parts: Parts,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<BTreeMap<String, AggResult>> {
        if spec.sub_aggs.is_empty() {
            return Ok(BTreeMap::new());
        }
        let mut out = self.level(&spec.sub_aggs, parts, tracker)?;
        self.formats(&spec.sub_aggs, &mut out)?;
        Ok(out)
    }

    fn formats(
        &self,
        tree: &AggTree,
        results: &mut BTreeMap<String, AggResult>,
    ) -> QuorixResult<()> {
        crate::key_format::apply_formats(tree, &[], &self.sec, Some(self.fields), results)
    }

    /// The results of `tree` over no documents.
    fn without_documents(&self, tree: &AggTree) -> QuorixResult<BTreeMap<String, AggResult>> {
        if tree.is_empty() {
            return Ok(BTreeMap::new());
        }
        crate::executor::execute_aggs_inner(tree, &[], &self.sec, self.ctx, None, |_, _, _| {})
    }

    fn agg(
        &self,
        spec: &AggSpec,
        part: Part,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<AggResult> {
        match (&spec.kind, part) {
            (AggKind::ScriptedMetric(script), Part::Metric(MetricState::Scripts(states))) => {
                crate::scripted::reduce_script_states(script, &states)
                    .map(|value| AggResult::ScriptedMetric(ScriptedMetricResult { value }))
            }
            (AggKind::Metric(metric), Part::Metric(state)) => {
                let render = crate::value_source::slot_field(&spec.kind, 0)
                    .and_then(|field| self.fields.get(&field))
                    .map(|(kind, format)| Render::for_column(*kind, format.as_deref()));
                state
                    .finish(metric, render.as_ref(), tracker)
                    .map(AggResult::Metric)
            }
            (_, Part::Metric(_)) => Err(damaged("a part belongs to another aggregation")),
            (_, Part::Buckets(buckets)) => self.buckets(spec, buckets, tracker),
        }
    }

    fn buckets(
        &self,
        spec: &AggSpec,
        buckets: Buckets,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<AggResult> {
        if let Some(places) = super::fixed_places(&spec.kind) {
            if places != buckets.list.len() {
                return Err(damaged("it has another number of buckets than the request"));
            }
            let list = buckets
                .list
                .into_iter()
                .map(|b| {
                    Ok(SingleBucketResult {
                        doc_count: b.doc_count,
                        sub_aggs: self.sub_aggs(spec, b.aggs, tracker)?,
                    })
                })
                .collect::<QuorixResult<Vec<_>>>()?;
            return self.placed(spec, list);
        }
        match &spec.kind {
            AggKind::Terms(s) => self.terms(spec, s, buckets, tracker).map(AggResult::Terms),
            AggKind::Histogram(s) => self
                .histogram(spec, s, buckets, tracker)
                .map(AggResult::Histogram),
            AggKind::DateHistogram(s) => self
                .date_histogram(spec, s, buckets, tracker)
                .map(AggResult::DateHistogram),
            AggKind::MultiTerms(s) => self
                .multi_terms(spec, s, buckets, tracker)
                .map(AggResult::MultiTerms),
            AggKind::RareTerms(_) => self
                .rare_terms(spec, buckets, tracker)
                .map(AggResult::RareTerms),
            AggKind::SignificantTerms(s) => {
                let limits = Limits {
                    heuristic: &s.heuristic,
                    min_doc_count: s.min_doc_count,
                    size: s.size,
                    shard_size: s.shard_size,
                    hash_order: true,
                };
                // The totals are left out when no index has the field. An index that maps it
                // counts its documents even when none of them has a value.
                let mapped = crate::value_source::slot_field(&spec.kind, 0)
                    .is_some_and(|field| self.columns.contains_key(&field))
                    || buckets
                        .extra
                        .get(1)
                        .is_some_and(|background| *background > 0);
                self.significant(spec, &limits, mapped, buckets, tracker)
                    .map(AggResult::SignificantTerms)
            }
            AggKind::SignificantText(s) => {
                let limits = Limits {
                    heuristic: &s.heuristic,
                    min_doc_count: s.min_doc_count,
                    size: s.size,
                    shard_size: s.shard_size,
                    hash_order: false,
                };
                self.significant(spec, &limits, true, buckets, tracker)
                    .map(AggResult::SignificantText)
            }
            AggKind::AdjacencyMatrix(_) => {
                let mut buckets = self.plain_terms(spec, buckets.list, tracker)?;
                buckets.sort_by(|a, b| a.key.as_filter_string().cmp(&b.key.as_filter_string()));
                Ok(AggResult::AdjacencyMatrix(AdjacencyMatrixResult {
                    buckets,
                }))
            }
            AggKind::Composite(s) => self
                .composite(spec, s, buckets, tracker)
                .map(AggResult::Composite),
            AggKind::GeohashGrid(s) => self
                .cells(spec, s.size, buckets, tracker)
                .map(AggResult::GeohashGrid),
            AggKind::GeotileGrid(s) => self
                .cells(spec, s.size, buckets, tracker)
                .map(AggResult::GeotileGrid),
            AggKind::GeohexGrid(s) => self
                .cells(spec, s.size, buckets, tracker)
                .map(AggResult::GeohexGrid),
            AggKind::AutoDateHistogram(s) => self.auto_date_histogram(spec, s, buckets, tracker),
            AggKind::Metric(MetricAggSpec::VariableWidthHistogram(s)) => {
                self.clusters(spec, s, buckets, tracker)
            }
            _ => Err(damaged("an aggregation has no partial result")),
        }
    }

    fn terms(
        &self,
        spec: &AggSpec,
        terms: &TermsAggSpec,
        buckets: Buckets,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<TermsResult> {
        let Buckets {
            shards,
            error,
            mut other,
            list,
            ..
        } = buckets;
        let total_error = shown_error(shards, error);
        let by_value = has_sub_agg_order(terms) && !spec.sub_aggs.is_empty();
        let mut rows = Vec::with_capacity(list.len());
        for bucket in list {
            if bucket.doc_count < terms.min_doc_count {
                continue;
            }
            let Key::Value(key) = bucket.key else {
                return Err(damaged("a term has no key"));
            };
            let mut parts = bucket.aggs;
            let sub_aggs = if by_value {
                self.sub_aggs(spec, std::mem::take(&mut parts), tracker)?
            } else {
                BTreeMap::new()
            };
            let error = match total_error {
                0 | UNBOUNDED_ERROR => total_error,
                all => all.saturating_add(bucket.aside).max(0),
            };
            rows.push((
                TermsBucket {
                    key_as_string: self.term_text(spec, &key),
                    key,
                    doc_count: bucket.doc_count,
                    doc_count_error_upper_bound: terms.show_term_doc_count_error.then_some(error),
                    sub_aggs,
                },
                parts,
            ));
        }
        rows.sort_by(|(a, _), (b, _)| compare_terms_buckets(a, b, &terms.order));
        for (dropped, _) in rows.drain(terms.size.min(rows.len())..) {
            other = other.saturating_add(dropped.doc_count);
        }
        let buckets = rows
            .into_iter()
            .map(|(mut bucket, parts)| {
                if !by_value {
                    bucket.sub_aggs = self.sub_aggs(spec, parts, tracker)?;
                }
                Ok(bucket)
            })
            .collect::<QuorixResult<_>>()?;
        Ok(TermsResult {
            doc_count_error_upper_bound: total_error,
            sum_other_doc_count: other,
            buckets,
        })
    }

    /// `key_as_string` of a term without a `format`.
    fn term_text(&self, spec: &AggSpec, key: &BucketKey) -> Option<String> {
        let column = crate::value_source::slot_field(&spec.kind, 0)
            .and_then(|field| self.fields.get(&field));
        let (kind, format) = match column {
            Some((kind, format)) => (*kind, format.as_deref()),
            // No index has the field: the request may say what the `missing` value is.
            None => match spec.value_sources.first()?.value_type.as_deref()? {
                "boolean" => (ColumnKind::Boolean, None),
                "date" => (ColumnKind::DateMillis, None),
                _ => return None,
            },
        };
        key_text(key, kind, format)
    }

    fn histogram(
        &self,
        spec: &AggSpec,
        histogram: &HistogramSpec,
        buckets: Buckets,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<HistogramResult> {
        let order = BucketOrder::new(&histogram.order, &spec.sub_aggs)?;
        let mut rows: BTreeMap<i64, (u64, Parts)> = BTreeMap::new();
        for bucket in buckets.list {
            let Key::Value(BucketKey::Float(key)) = bucket.key else {
                return Err(damaged("a histogram has a key that is not a number"));
            };
            let number = crate::histogram::bucket_number(histogram, key);
            rows.insert(number, (bucket.doc_count, bucket.aggs));
        }
        if histogram.min_doc_count == 0 {
            let seen = ends(&rows);
            for number in crate::histogram::numbers_to_fill(histogram, seen, &self.ctx)? {
                rows.entry(number).or_default();
            }
        }
        let shown_as = self
            .columns
            .get(&histogram.field)
            .map(|c| c.type_name.as_str());
        let mut out = Vec::with_capacity(rows.len());
        for (number, (doc_count, parts)) in rows {
            if doc_count < histogram.min_doc_count {
                continue;
            }
            let key = crate::histogram::bucket_key(histogram, number);
            out.push(HistogramBucket {
                key,
                key_as_string: match shown_as {
                    Some("boolean") => Some((key != 0.0).to_string()),
                    Some("date" | "date_range") => Some(crate::histogram::format_epoch_millis(
                        key as i64,
                        &jiff::tz::TimeZone::UTC,
                    )),
                    _ => None,
                },
                doc_count,
                sub_aggs: self.sub_aggs(spec, parts, tracker)?,
            });
        }
        order.sort(&mut out);
        Ok(crate::histogram::histogram_result(out, histogram.keyed))
    }

    fn date_histogram(
        &self,
        spec: &AggSpec,
        histogram: &DateHistogramSpec,
        buckets: Buckets,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<DateHistogramResult> {
        let order = BucketOrder::new(&histogram.order, &spec.sub_aggs)?;
        if histogram.extended_bounds.is_some() && histogram.hard_bounds.is_some() {
            // The bounds are compared with each other there.
            self.empty(AggKind::DateHistogram(histogram.clone()))?;
        }
        let mut rows: BTreeMap<i64, (u64, Parts)> = BTreeMap::new();
        for bucket in buckets.list {
            let Key::Value(BucketKey::Integer(key)) = bucket.key else {
                return Err(damaged("a date histogram has a key that is not a date"));
            };
            rows.insert(key, (bucket.doc_count, bucket.aggs));
        }
        if histogram.min_doc_count == 0 {
            let seen = ends(&rows);
            for key in crate::histogram::date_keys_to_fill(histogram, seen, &self.ctx)? {
                rows.entry(key).or_default();
            }
        }
        let mut out = Vec::with_capacity(rows.len());
        for (key, (doc_count, parts)) in rows {
            if doc_count < histogram.min_doc_count {
                continue;
            }
            out.push(DateHistogramBucket {
                key_as_string: crate::histogram::date_histogram_key_string(histogram, key)?,
                key,
                doc_count,
                sub_aggs: self.sub_aggs(spec, parts, tracker)?,
            });
        }
        order.sort(&mut out);
        Ok(crate::histogram::date_histogram_result(
            out,
            histogram.keyed,
        ))
    }

    fn multi_terms(
        &self,
        spec: &AggSpec,
        multi: &MultiTermsSpec,
        buckets: Buckets,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<MultiTermsResult> {
        let total_error = shown_error(buckets.shards, buckets.error);
        let by_value = multi
            .order
            .iter()
            .any(|o| matches!(o.key, TermsOrderKey::SubAgg(_)));
        let mut rows = Vec::with_capacity(buckets.list.len());
        for bucket in buckets.list {
            if bucket.doc_count < multi.min_doc_count {
                continue;
            }
            let Key::Many(key) = bucket.key else {
                return Err(damaged("a bucket of several terms has another key"));
            };
            let mut parts = bucket.aggs;
            let sub_aggs = if by_value {
                self.sub_aggs(spec, std::mem::take(&mut parts), tracker)?
            } else {
                BTreeMap::new()
            };
            let error = match total_error {
                0 | UNBOUNDED_ERROR => total_error,
                all => all.saturating_add(bucket.aside).max(0),
            };
            let shown = MultiTermsBucket {
                key: key.into_iter().flatten().collect(),
                key_as_string: String::new(),
                doc_count: bucket.doc_count,
                doc_count_error_upper_bound: multi.show_term_doc_count_error.then_some(error),
                sub_aggs,
            };
            rows.push((shown, parts));
        }
        let (rows, dropped) = crate::advanced_buckets::order_multi_terms(multi, rows);
        let list = rows
            .into_iter()
            .map(|(mut bucket, parts)| {
                if !by_value {
                    bucket.sub_aggs = self.sub_aggs(spec, parts, tracker)?;
                }
                Ok(bucket)
            })
            .collect::<QuorixResult<_>>()?;
        Ok(MultiTermsResult {
            doc_count_error_upper_bound: total_error,
            sum_other_doc_count: buckets.other.saturating_add(dropped),
            buckets: list,
        })
    }

    /// Buckets of one key without more to show than their documents.
    fn plain_terms(
        &self,
        spec: &AggSpec,
        list: Vec<Bucket>,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<Vec<TermsBucket>> {
        list.into_iter()
            .map(|bucket| {
                let Key::Value(key) = bucket.key else {
                    return Err(damaged("a term has no key"));
                };
                Ok(TermsBucket {
                    key,
                    key_as_string: None,
                    doc_count: bucket.doc_count,
                    doc_count_error_upper_bound: None,
                    sub_aggs: self.sub_aggs(spec, bucket.aggs, tracker)?,
                })
            })
            .collect()
    }

    fn rare_terms(
        &self,
        spec: &AggSpec,
        buckets: Buckets,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<RareTermsResult> {
        let mut buckets = self.plain_terms(spec, buckets.list, tracker)?;
        let column = crate::value_source::slot_field(&spec.kind, 0)
            .and_then(|field| self.fields.get(&field));
        crate::advanced_buckets::order_rare_terms(
            &mut buckets,
            column.map(|(kind, _)| *kind),
            column.and_then(|(_, format)| format.as_deref()),
        );
        Ok(RareTermsResult { buckets })
    }

    fn significant(
        &self,
        spec: &AggSpec,
        limits: &Limits<'_>,
        mapped: bool,
        buckets: Buckets,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<SignificantTermsResult> {
        let &[foreground, background] = buckets.extra.as_slice() else {
            return Err(damaged("significant terms have no totals"));
        };
        let mut scorer = SignificanceScorer::new(limits.heuristic);
        let mut scored = Vec::new();
        for bucket in buckets.list {
            if bucket.doc_count < limits.min_doc_count {
                continue;
            }
            let Key::Value(key) = bucket.key else {
                return Err(damaged("a term has no key"));
            };
            let own_background = u64::try_from(bucket.aside).unwrap_or(0);
            let score = scorer.score(bucket.doc_count, foreground, own_background, background)?;
            if score > 0.0 {
                scored.push((key, bucket.doc_count, own_background, score, bucket.aggs));
            }
        }
        let ranked = crate::advanced_buckets::rank_significant(
            scored,
            limits.shard_size,
            limits.size,
            limits.hash_order,
        );
        let list = ranked
            .into_iter()
            .map(|(key, doc_count, bg_count, score, parts)| {
                Ok(SignificantTermsBucket {
                    key,
                    key_as_string: None,
                    doc_count,
                    score,
                    bg_count,
                    sub_aggs: self.sub_aggs(spec, parts, tracker)?,
                })
            })
            .collect::<QuorixResult<_>>()?;
        Ok(SignificantTermsResult {
            doc_count: mapped.then_some(foreground),
            bg_count: mapped.then_some(background),
            buckets: list,
        })
    }

    fn composite(
        &self,
        spec: &AggSpec,
        composite: &CompositeSpec,
        buckets: Buckets,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<CompositeResult> {
        let rows = buckets
            .list
            .into_iter()
            .map(|bucket| match bucket.key {
                Key::Many(key) if key.len() == composite.sources.len() => {
                    let key = key.into_iter().map(composite_value).collect();
                    Ok((key, (bucket.doc_count, bucket.aggs)))
                }
                _ => Err(damaged("a composite bucket has another key")),
            })
            .collect::<QuorixResult<Vec<_>>>()?;
        let buckets = crate::composite::first_page(composite, rows)
            .into_iter()
            .map(|(key, (doc_count, parts))| {
                Ok(CompositeBucket {
                    key,
                    doc_count,
                    sub_aggs: self.sub_aggs(spec, parts, tracker)?,
                })
            })
            .collect::<QuorixResult<Vec<_>>>()?;
        Ok(CompositeResult {
            after_key: buckets.last().map(|bucket| bucket.key.clone()),
            buckets,
        })
    }

    fn cells(
        &self,
        spec: &AggSpec,
        size: usize,
        buckets: Buckets,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<GeoGridResult> {
        let mut rows = buckets
            .list
            .into_iter()
            .map(|bucket| match bucket.key {
                Key::Value(BucketKey::String(key)) => Ok((key, bucket.doc_count, bucket.aggs)),
                _ => Err(damaged("a cell of a grid has another key")),
            })
            .collect::<QuorixResult<Vec<_>>>()?;
        rows.sort_by(|a, b| crate::geo_buckets::compare_cells((&a.0, a.1), (&b.0, b.1)));
        rows.truncate(size);
        let buckets = rows
            .into_iter()
            .map(|(key, doc_count, parts)| {
                Ok(GeoGridBucket {
                    key,
                    doc_count,
                    sub_aggs: self.sub_aggs(spec, parts, tracker)?,
                })
            })
            .collect::<QuorixResult<_>>()?;
        Ok(GeoGridResult { buckets })
    }

    /// Merges the sub-aggregations of buckets that become one here.
    fn joined(&self, spec: &AggSpec, mut levels: Vec<Parts>) -> QuorixResult<Parts> {
        if levels.len() <= 1 {
            return Ok(levels.pop().unwrap_or_default());
        }
        // The keys have the types of the merged columns already.
        let merge = Merge {
            columns: &Columns::new(),
            max_buckets: self.ctx.max_buckets(),
            places: std::collections::HashMap::new(),
        };
        merge.level(&spec.sub_aggs, "", levels)
    }

    fn auto_date_histogram(
        &self,
        spec: &AggSpec,
        auto: &AutoDateHistogramSpec,
        buckets: Buckets,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<AggResult> {
        let &[lo, hi] = buckets.extra.as_slice() else {
            return self
                .empty(spec.kind.clone())?
                .ok_or_else(|| damaged("an aggregation has no partial result"));
        };
        let times = (lo as i64, hi as i64);
        let zone = crate::histogram::resolve_time_zone(auto.time_zone.as_deref())?;
        let unit = crate::histogram::auto_unit(auto, times.0, times.1, &zone)?;
        let limit = self.ctx.max_buckets();
        let (starts, merge) = crate::histogram::auto_starts(auto, unit, times, &zone, limit, true)?;
        let mut rows: Vec<(u64, Vec<Parts>)> = vec![(0, Vec::new()); starts.len()];
        for bucket in buckets.list {
            let Key::Value(BucketKey::Integer(key)) = bucket.key else {
                return Err(damaged("a date histogram has a key that is not a date"));
            };
            let at = starts
                .partition_point(|&start| start <= key)
                .saturating_sub(1);
            if let Some((doc_count, levels)) = rows.get_mut(at) {
                *doc_count = doc_count.saturating_add(bucket.doc_count);
                levels.push(bucket.aggs);
            }
        }
        let format = crate::histogram::first_date_format(auto.format.as_deref());
        let buckets = starts
            .into_iter()
            .zip(rows)
            .map(|(key, (doc_count, levels))| {
                Ok(DateHistogramBucket {
                    key_as_string: crate::histogram::format_epoch_millis_with_format(
                        key, &zone, format,
                    ),
                    key,
                    doc_count,
                    sub_aggs: self.sub_aggs(spec, self.joined(spec, levels)?, tracker)?,
                })
            })
            .collect::<QuorixResult<_>>()?;
        Ok(AggResult::AutoDateHistogram(AutoDateHistogramResult {
            buckets,
            interval: crate::histogram::auto_interval(unit, merge),
        }))
    }

    fn clusters(
        &self,
        spec: &AggSpec,
        histogram: &VariableWidthHistogramSpec,
        buckets: Buckets,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<AggResult> {
        let mut clusters = Vec::with_capacity(buckets.list.len());
        for bucket in buckets.list {
            let Key::Many(key) = bucket.key else {
                return Err(damaged("a cluster has another key"));
            };
            let &[
                Some(BucketKey::Float(centroid)),
                Some(BucketKey::Float(min)),
                Some(BucketKey::Float(max)),
            ] = key.as_slice()
            else {
                return Err(damaged("a cluster has another key"));
            };
            clusters.push(Cluster {
                centroid,
                min,
                max,
                size: bucket.doc_count,
                docs: vec![bucket.aggs],
            });
        }
        clusters.sort_by(|a, b| a.centroid.total_cmp(&b.centroid));
        let buckets = crate::vwh::reduce(clusters, histogram.buckets)
            .into_iter()
            .map(|cluster| {
                Ok(VariableWidthHistogramBucket {
                    min: cluster.min,
                    key: cluster.centroid,
                    max: cluster.max,
                    doc_count: cluster.size,
                    sub_aggs: self.sub_aggs(spec, self.joined(spec, cluster.docs)?, tracker)?,
                })
            })
            .collect::<QuorixResult<_>>()?;
        Ok(AggResult::Metric(MetricResult::VariableWidthHistogram(
            VariableWidthHistogramResult { buckets },
        )))
    }

    /// The result of an aggregation without sub-aggregations over no documents.
    fn empty(&self, kind: AggKind) -> QuorixResult<Option<AggResult>> {
        let mut tree = AggTree::new();
        tree.insert("empty", AggSpec::new(kind));
        Ok(self.without_documents(&tree)?.remove("empty"))
    }

    /// Fills the counts of the shards into the ranges as the request shows them.
    fn ranges(&self, spec: &AggSpec, list: Vec<SingleBucketResult>) -> QuorixResult<AggResult> {
        let mut kind = spec.kind.clone();
        let keyed = match &mut kind {
            AggKind::Range(s) => std::mem::take(&mut s.keyed),
            AggKind::DateRange(s) => std::mem::take(&mut s.keyed),
            AggKind::IpRange(s) => std::mem::take(&mut s.keyed),
            AggKind::GeoDistance(s) => std::mem::take(&mut s.keyed),
            _ => return Err(damaged("an aggregation has no partial result")),
        };
        macro_rules! fill {
            ($buckets:expr, $agg:ident, $result:ident) => {{
                let mut buckets = $buckets;
                for (bucket, own) in buckets.iter_mut().zip(list) {
                    bucket.doc_count = own.doc_count;
                    bucket.sub_aggs = own.sub_aggs;
                }
                AggResult::$agg(if keyed {
                    let by_key = buckets
                        .into_iter()
                        .filter_map(|mut bucket| Some((bucket.key.take()?, bucket)));
                    $result::Keyed {
                        buckets: by_key.collect(),
                    }
                } else {
                    $result::Unkeyed { buckets }
                })
            }};
        }
        Ok(match self.empty(kind)? {
            Some(AggResult::Range(RangeResult::Unkeyed { buckets })) => {
                fill!(buckets, Range, RangeResult)
            }
            Some(AggResult::DateRange(DateRangeResult::Unkeyed { buckets })) => {
                fill!(buckets, DateRange, DateRangeResult)
            }
            Some(AggResult::IpRange(IpRangeResult::Unkeyed { buckets })) => {
                fill!(buckets, IpRange, IpRangeResult)
            }
            Some(AggResult::GeoDistance(GeoDistanceResult::Unkeyed { mut buckets })) => {
                for (bucket, own) in buckets.iter_mut().zip(list) {
                    bucket.doc_count = own.doc_count;
                    bucket.sub_aggs = own.sub_aggs;
                }
                AggResult::GeoDistance(if keyed {
                    let by_key = buckets
                        .into_iter()
                        .map(|mut bucket| (std::mem::take(&mut bucket.key), bucket));
                    GeoDistanceResult::Keyed {
                        buckets: by_key.collect(),
                    }
                } else {
                    GeoDistanceResult::Unkeyed { buckets }
                })
            }
            _ => return Err(damaged("an aggregation has no partial result")),
        })
    }

    /// The result of an aggregation whose request names its buckets.
    fn placed(&self, spec: &AggSpec, list: Vec<SingleBucketResult>) -> QuorixResult<AggResult> {
        if let AggKind::Filters(filters) = &spec.kind {
            return Ok(AggResult::Filters(match &filters.filters {
                FiltersInput::Anonymous(_) => FiltersResult::Anonymous { buckets: list },
                FiltersInput::Keyed(named) => {
                    let other = filters
                        .other_bucket_key
                        .clone()
                        .unwrap_or_else(|| DEFAULT_FILTERS_OTHER_BUCKET_KEY.to_owned());
                    let keys = named.keys().cloned().chain(std::iter::once(other));
                    FiltersResult::Keyed {
                        buckets: keys.zip(list).collect(),
                    }
                }
            }));
        }
        if matches!(
            spec.kind,
            AggKind::Range(_)
                | AggKind::DateRange(_)
                | AggKind::IpRange(_)
                | AggKind::GeoDistance(_)
        ) {
            return self.ranges(spec, list);
        }
        let single = list
            .into_iter()
            .next()
            .map(Box::new)
            .ok_or_else(|| damaged("a bucket is missing"))?;
        Ok(match &spec.kind {
            AggKind::Filter(_) => AggResult::Filter(single),
            AggKind::Missing(_) => AggResult::Missing(single),
            AggKind::Global(_) => AggResult::Global(single),
            AggKind::Sampler(_) => AggResult::Sampler(single),
            AggKind::DiversifiedSampler(_) => AggResult::DiversifiedSampler(single),
            AggKind::Nested(_) => AggResult::Nested(single),
            AggKind::ReverseNested(_) => AggResult::ReverseNested(single),
            AggKind::Children(_) => AggResult::Children(single),
            AggKind::Parent(_) => AggResult::Parent(single),
            _ => return Err(damaged("an aggregation has no partial result")),
        })
    }
}
