//! `variable_width_histogram`: clusters of values as the reference forms them. The first
//! `initial_buffer` values are sorted and cut into groups of equal size, every later value joins
//! the nearest cluster or opens its own, and the clusters are then merged down to `buckets`.

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;
use quorix_query::SelectionMask;

use crate::ast::{
    AggKind, AggTree, FiltersInput, MetricAggSpec, MetricResult, VariableWidthHistogramBucket,
    VariableWidthHistogramResult, VariableWidthHistogramSpec,
};
use crate::histogram::{for_each_segment_f64, run_sub_aggs_for_bucket};
use crate::traits::AggContext;

/// Refuses the aggregation below one that collects into several buckets.
pub(crate) fn check_nesting(tree: &AggTree) -> QuorixResult<()> {
    for (_, spec) in tree.iter() {
        if has_several_buckets(&spec.kind) {
            if holds_variable_width_histogram(&spec.sub_aggs) {
                return Err(QuorixError::IllegalArgument {
                    reason: "[variable_width_histogram] cannot be nested inside an aggregation that collects more than a single bucket.".to_owned(),
                });
            }
        } else {
            check_nesting(&spec.sub_aggs)?;
        }
    }
    Ok(())
}

fn holds_variable_width_histogram(tree: &AggTree) -> bool {
    tree.iter().any(|(_, spec)| {
        matches!(
            spec.kind,
            AggKind::Metric(MetricAggSpec::VariableWidthHistogram(_))
        ) || holds_variable_width_histogram(&spec.sub_aggs)
    })
}

fn has_several_buckets(kind: &AggKind) -> bool {
    match kind {
        AggKind::Metric(MetricAggSpec::VariableWidthHistogram(_))
        | AggKind::Terms(_)
        | AggKind::MultiTerms(_)
        | AggKind::RareTerms(_)
        | AggKind::SignificantTerms(_)
        | AggKind::SignificantText(_)
        | AggKind::AdjacencyMatrix(_)
        | AggKind::Histogram(_)
        // These collect as if there were several buckets, whatever they return.
        | AggKind::Children(_)
        | AggKind::Parent(_)
        | AggKind::Sampler(_)
        | AggKind::DiversifiedSampler(_)
        | AggKind::DateHistogram(_)
        | AggKind::AutoDateHistogram(_)
        | AggKind::Composite(_)
        | AggKind::GeohashGrid(_)
        | AggKind::GeotileGrid(_)
        | AggKind::GeohexGrid(_) => true,
        // A fixed list of one bucket is still one bucket.
        AggKind::Range(s) => s.ranges.len() > 1,
        AggKind::DateRange(s) => s.ranges.len() > 1,
        AggKind::IpRange(s) => s.ranges.len() > 1,
        AggKind::GeoDistance(s) => s.ranges.len() > 1,
        AggKind::Filters(s) => {
            let filters = match &s.filters {
                FiltersInput::Keyed(named) => named.len(),
                FiltersInput::Anonymous(list) => list.len(),
            };
            filters + usize::from(s.other_bucket || s.other_bucket_key.is_some()) > 1
        }
        _ => false,
    }
}

type Doc = (usize, u32);

pub(crate) struct Cluster<T> {
    pub(crate) centroid: f64,
    pub(crate) min: f64,
    pub(crate) max: f64,
    /// Values in the cluster.
    pub(crate) size: u64,
    /// Documents for the sub-aggregations, or what parts of a result know about them; empty
    /// without sub-aggregations.
    pub(crate) docs: Vec<T>,
}

impl Cluster<Doc> {
    fn new(value: f64, doc: Doc, keep_docs: bool) -> Self {
        Self {
            centroid: value,
            min: value,
            max: value,
            size: 1,
            docs: if keep_docs { vec![doc] } else { Vec::new() },
        }
    }

    fn add(&mut self, value: f64, doc: Doc, keep_docs: bool) {
        self.max = self.max.max(value);
        self.min = self.min.min(value);
        self.centroid = (self.centroid * self.size as f64 + value) / (self.size as f64 + 1.0);
        self.size += 1;
        if keep_docs {
            self.docs.push(doc);
        }
    }
}

/// The clustering state of one collection.
struct Clustering {
    shard_size: usize,
    initial_buffer: usize,
    keep_docs: bool,
    /// Values that are not clustered yet, in collection order.
    buffer: Vec<(f64, Doc)>,
    /// Sorted by centroid; empty until the buffer is cut into clusters.
    clusters: Vec<Cluster<Doc>>,
    average_distance: f64,
}

impl Clustering {
    fn collect(&mut self, value: f64, doc: Doc) {
        if self.clusters.is_empty() {
            self.buffer.push((value, doc));
            if self.buffer.len() >= self.initial_buffer {
                self.cluster_buffer();
            }
            return;
        }
        let mut nearest = nearest(&self.clusters, value);
        let distance = (self.clusters[nearest].centroid - value).abs();
        if distance > 2.0 * self.average_distance && self.clusters.len() < self.shard_size {
            if value > self.clusters[nearest].centroid {
                nearest += 1;
            }
            self.clusters
                .insert(nearest, Cluster::new(value, doc, self.keep_docs));
            self.update_average_distance();
        } else {
            self.clusters[nearest].add(value, doc, self.keep_docs);
            if nearest == 0 || nearest == self.clusters.len() - 1 {
                self.update_average_distance();
            }
        }
    }

    fn update_average_distance(&mut self) {
        if let (Some(first), Some(last)) = (self.clusters.first(), self.clusters.last()) {
            self.average_distance =
                (last.centroid - first.centroid) / (self.clusters.len() as f64 - 1.0);
        }
    }

    fn cluster_buffer(&mut self) {
        let mut buffer = std::mem::take(&mut self.buffer);
        let count = buffer.len();
        // 3/4 of `shard_size` leaves room for distant values that come later.
        let groups = (self.shard_size as u128 * 3 / 4).max(1) as usize;
        let per_group = count.div_ceil(groups).max(1);
        buffer.sort_by(|a, b| a.0.total_cmp(&b.0));
        for group in buffer.chunks(per_group) {
            let mut values = group.iter();
            if let Some(&(value, doc)) = values.next() {
                let mut cluster = Cluster::new(value, doc, self.keep_docs);
                for &(value, doc) in values {
                    cluster.add(value, doc, self.keep_docs);
                }
                self.clusters.push(cluster);
            }
        }
        if count > 1 {
            self.update_average_distance();
        }
    }
}

/// The cluster with the centroid closest to `value`, found the way the reference searches.
fn nearest(clusters: &[Cluster<Doc>], value: f64) -> usize {
    let closer = |a: usize, b: usize| {
        if (clusters[a].centroid - value).abs() < (clusters[b].centroid - value).abs() {
            a
        } else {
            b
        }
    };
    let (mut from, mut to) = (0, clusters.len() - 1);
    while from < to {
        let mid = usize::midpoint(from, to);
        match clusters[mid].centroid.total_cmp(&value) {
            std::cmp::Ordering::Equal => return mid,
            std::cmp::Ordering::Less => {
                if clusters[mid + 1].centroid.total_cmp(&value).is_gt() {
                    return closer(mid, mid + 1);
                }
                from = mid + 1;
            }
            std::cmp::Ordering::Greater => {
                if mid > from {
                    if clusters[mid - 1].centroid.total_cmp(&value).is_lt() {
                        return closer(mid, mid - 1);
                    }
                } else if mid == 0 {
                    return mid;
                }
                to = mid - 1;
            }
        }
    }
    from
}

/// Joins `parts`, which are neighbors in centroid order, into one cluster.
fn join<T>(mut parts: Vec<Cluster<T>>) -> Option<Cluster<T>> {
    if parts.len() == 1 {
        return parts.pop();
    }
    // The reference adds up from the last neighbor down, with the first one at the end.
    if let Some(first) = (!parts.is_empty()).then(|| parts.remove(0)) {
        parts.reverse();
        parts.push(first);
    }
    let mut size = 0_u64;
    let mut sum = 0.0_f64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut docs = Vec::new();
    for part in parts {
        size += part.size;
        sum += part.size as f64 * part.centroid;
        min = min.min(part.min);
        max = max.max(part.max);
        docs.extend(part.docs);
    }
    (size > 0).then(|| Cluster {
        centroid: sum / size as f64,
        min,
        max,
        size,
        docs,
    })
}

/// Joins every run of neighbors whose lengths `runs` names.
fn join_runs<T>(clusters: Vec<Cluster<T>>, runs: &[usize]) -> Vec<Cluster<T>> {
    let mut rest = clusters.into_iter();
    runs.iter()
        .filter_map(|&len| join(rest.by_ref().take(len).collect()))
        .collect()
}

/// Joins the two closest neighbors until `target` clusters are left.
fn merge_to<T>(clusters: Vec<Cluster<T>>, target: usize) -> Vec<Cluster<T>> {
    // (centroid, values, clusters of the run)
    let mut plan: Vec<(f64, u64, usize)> =
        clusters.iter().map(|c| (c.centroid, c.size, 1)).collect();
    while plan.len() > target {
        let mut closest = 0;
        let mut smallest = f64::INFINITY;
        for (i, pair) in plan.windows(2).enumerate() {
            let distance = pair[1].0 - pair[0].0;
            if distance < smallest {
                closest = i;
                smallest = distance;
            }
        }
        let (centroid, size, len) = plan.remove(closest + 1);
        let left = &mut plan[closest];
        left.0 = (left.0 * left.1 as f64 + centroid * size as f64) / (left.1 + size) as f64;
        left.1 += size;
        left.2 += len;
    }
    let runs: Vec<usize> = plan.iter().map(|&(_, _, len)| len).collect();
    join_runs(clusters, &runs)
}

/// The steps that turn the clusters of a collection, sorted by centroid, into the buckets of the
/// response.
pub(crate) fn reduce<T>(clusters: Vec<Cluster<T>>, target: usize) -> Vec<Cluster<T>> {
    let equal_runs = |clusters: &[Cluster<T>], same: fn(&Cluster<T>, &Cluster<T>) -> bool| {
        clusters
            .chunk_by(same)
            .map(<[Cluster<T>]>::len)
            .collect::<Vec<_>>()
    };
    let runs = equal_runs(&clusters, |a, b| a.centroid.total_cmp(&b.centroid).is_eq());
    let clusters = merge_to(join_runs(clusters, &runs), target);
    let runs = equal_runs(&clusters, |a, b| a.min == b.min);
    let mut clusters = join_runs(clusters, &runs);
    // Overlapping neighbors get a common bound.
    for i in 1..clusters.len() {
        let previous_max = clusters[i - 1].max;
        if clusters[i].min < previous_max {
            clusters[i].min = f64::midpoint(previous_max, clusters[i].min);
            clusters[i - 1].max = clusters[i].min;
        }
    }
    clusters
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_variable_width_histogram(
    name: &str,
    spec: &VariableWidthHistogramSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
) -> QuorixResult<MetricResult> {
    let illegal = |reason: String| QuorixError::IllegalArgument { reason };
    let max_buckets = ctx.max_buckets();
    if spec.buckets as u64 > max_buckets {
        return Err(illegal(format!("buckets must be less than {max_buckets}")));
    }
    let unsupported = segments.iter().find_map(|segment| {
        let fid = segment.field_id_by_name(&spec.field, sec)?;
        let info = segment.field_info(fid, sec)?;
        matches!(info.field_type.as_str(), "date" | "date_nanos" | "boolean")
            .then(|| info.field_type.clone())
    });
    if let Some(field_type) = unsupported {
        return Err(illegal(format!(
            "Field [{}] of type [{field_type}] is not supported for aggregation [variable_width_histogram]",
            spec.field
        )));
    }
    let shard_size = spec
        .shard_size
        .unwrap_or_else(|| spec.buckets.saturating_mul(50));
    let initial_buffer = spec
        .initial_buffer
        .unwrap_or_else(|| shard_size.saturating_mul(10).min(50_000));
    if initial_buffer < spec.buckets {
        return Err(illegal(format!(
            "initial_buffer must be at least buckets but was [{initial_buffer}<{}] for [{name}]",
            spec.buckets
        )));
    }
    let merge_init = (shard_size as u128 * 3 / 4) as usize;
    if merge_init < spec.buckets {
        return Err(illegal(format!(
            "3/4 of shard_size must be at least buckets but was [{merge_init}<{}] for [{name}]",
            spec.buckets
        )));
    }

    let mut clustering = Clustering {
        shard_size,
        initial_buffer,
        keep_docs: !sub_aggs.is_empty(),
        buffer: Vec::new(),
        clusters: Vec::new(),
        average_distance: 0.0,
    };
    for (seg_idx, segment) in segments.iter().enumerate() {
        // The values of a document are taken in ascending order, each one once.
        let mut current: Option<u32> = None;
        let mut values: Vec<f64> = Vec::new();
        let mut flush = |doc: u32, values: &mut Vec<f64>| {
            values.sort_unstable_by(f64::total_cmp);
            values.dedup();
            for value in values.drain(..) {
                clustering.collect(value, (seg_idx, doc));
            }
        };
        for_each_segment_f64(
            seg_idx,
            segment.as_ref(),
            &spec.field,
            sec,
            spec.missing,
            fill_mask,
            |doc, value| {
                if current != Some(doc)
                    && let Some(previous) = current.replace(doc)
                {
                    flush(previous, &mut values);
                }
                current = Some(doc);
                values.push(value);
            },
        )?;
        if let Some(last) = current {
            flush(last, &mut values);
        }
    }
    if clustering.clusters.is_empty() {
        clustering.cluster_buffer();
    }

    let clusters = if ctx.partial().is_some() {
        // The clusters of all parts are merged down together.
        clustering.clusters
    } else {
        reduce(clustering.clusters, spec.buckets)
    };
    let mut buckets = Vec::new();
    for cluster in clusters {
        let sub = if sub_aggs.is_empty() {
            BTreeMap::new()
        } else {
            let mut docs = vec![Vec::new(); segments.len()];
            for (segment, doc) in cluster.docs {
                docs[segment].push(doc);
            }
            for list in &mut docs {
                list.sort_unstable();
                list.dedup();
            }
            run_sub_aggs_for_bucket(sub_aggs, segments, &docs, sec, ctx)?
        };
        buckets.push(VariableWidthHistogramBucket {
            key: cluster.centroid,
            min: cluster.min,
            max: cluster.max,
            doc_count: cluster.size,
            sub_aggs: sub,
        });
    }
    Ok(MetricResult::VariableWidthHistogram(
        VariableWidthHistogramResult { buckets },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buckets(values: &[f64], shard_size: usize, initial_buffer: usize) -> Vec<Cluster<Doc>> {
        let mut clustering = Clustering {
            shard_size,
            initial_buffer,
            keep_docs: false,
            buffer: Vec::new(),
            clusters: Vec::new(),
            average_distance: 0.0,
        };
        for &value in values {
            clustering.collect(value, (0, 0));
        }
        if clustering.clusters.is_empty() {
            clustering.cluster_buffer();
        }
        reduce(clustering.clusters, 2)
    }

    fn shape(clusters: &[Cluster<Doc>]) -> Vec<(f64, f64, f64, u64)> {
        clusters
            .iter()
            .map(|c| (c.min, c.centroid, c.max, c.size))
            .collect()
    }

    #[test]
    fn buffered_values_are_cut_into_equal_groups_before_they_are_merged() {
        // Three groups of two values, not the two closest-gap clusters.
        let clusters = buckets(&[1.0, 2.0, 3.0, 4.0, 5.0, 50.0], 4, 100);
        assert_eq!(shape(&clusters), [(1.0, 2.5, 4.0, 4), (5.0, 27.5, 50.0, 2)]);
    }

    #[test]
    fn a_value_after_the_buffer_joins_the_nearest_cluster_or_opens_one() {
        // 0, 10 are clustered; 11 joins 10; 100 is far and opens a cluster.
        let clusters = buckets(&[0.0, 10.0, 11.0, 100.0], 4, 2);
        assert_eq!(
            shape(&clusters),
            [(0.0, 7.0, 11.0, 3), (100.0, 100.0, 100.0, 1)]
        );
    }
}
