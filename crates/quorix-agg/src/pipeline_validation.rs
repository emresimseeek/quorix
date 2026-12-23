//! Request-time checks of pipeline aggregations, reported the way OpenSearch does: one
//! `action_request_validation_exception` listing every failure as `n: text;`.

use quorix_common::{QuorixError, QuorixResult};

use crate::ast::{AggKind, AggSpec, AggTree, PipelineAggSpec};

/// Checks all pipeline aggregations of the tree.
pub(crate) fn validate_pipelines(tree: &AggTree) -> QuorixResult<()> {
    let mut errors = Vec::new();
    validate_level(tree, None, &mut errors);
    if errors.is_empty() {
        return Ok(());
    }
    let mut reason = String::from("Validation Failed: ");
    for (i, error) in errors.iter().enumerate() {
        reason.push_str(&format!("{}: {error};", i + 1));
    }
    Err(QuorixError::ActionRequestValidation { reason })
}

fn validate_level(tree: &AggTree, parent: Option<&AggSpec>, errors: &mut Vec<String>) {
    let pipelines: Vec<(&String, &PipelineAggSpec)> = tree
        .aggs
        .iter()
        .filter_map(|(name, spec)| match &spec.kind {
            AggKind::Pipeline(p) => Some((name, p)),
            _ => None,
        })
        .collect();
    let mut done = Vec::new();
    let unresolved = pipelines
        .iter()
        .find_map(|(name, pipe)| resolve_order(tree, name, pipe, &mut Vec::new(), &mut done));
    if let Some(error) = unresolved {
        errors.push(error);
    } else {
        for (name, pipe) in &pipelines {
            validate_one(name, pipe, tree, parent, errors);
        }
    }
    for spec in tree.aggs.values() {
        if !matches!(spec.kind, AggKind::Pipeline(_)) {
            validate_level(&spec.sub_aggs, Some(spec), errors);
        }
    }
}

/// Follows the paths of `pipe` through the other pipelines of its level, depth first. Returns
/// the text of the first path that leads nowhere or back to a pipeline still being followed.
fn resolve_order<'a>(
    tree: &'a AggTree,
    name: &'a str,
    pipe: &'a PipelineAggSpec,
    open: &mut Vec<&'a str>,
    done: &mut Vec<&'a str>,
) -> Option<String> {
    if open.contains(&name) {
        return Some(format!(
            "Cyclical dependency found with pipeline aggregator [{name}]"
        ));
    }
    if done.contains(&name) {
        return None;
    }
    open.push(name);
    for path in bucket_paths(pipe) {
        if let Some(error) = resolve_path(tree, &path) {
            return Some(error);
        }
        if path == "_count" || path == "_key" {
            continue;
        }
        if let Some((next, spec)) = tree.aggs.get_key_value(element_names(&path)[0])
            && let AggKind::Pipeline(next_pipe) = &spec.kind
            && let Some(error) = resolve_order(tree, next, next_pipe, open, done)
        {
            return Some(error);
        }
    }
    open.pop();
    done.push(name);
    None
}

fn bucket_paths(pipe: &PipelineAggSpec) -> Vec<String> {
    match pipe {
        PipelineAggSpec::AvgBucket(s)
        | PipelineAggSpec::SumBucket(s)
        | PipelineAggSpec::MinBucket(s)
        | PipelineAggSpec::MaxBucket(s)
        | PipelineAggSpec::StatsBucket(s) => vec![s.buckets_path.clone()],
        PipelineAggSpec::ExtendedStatsBucket(s) => vec![s.buckets_path.clone()],
        PipelineAggSpec::PercentilesBucket(s) => vec![s.buckets_path.clone()],
        PipelineAggSpec::CumulativeSum(s) => vec![s.buckets_path.clone()],
        PipelineAggSpec::Derivative(s) => vec![s.buckets_path.clone()],
        PipelineAggSpec::SerialDiff(s) => vec![s.buckets_path.clone()],
        PipelineAggSpec::MovingFn(s) => vec![s.buckets_path.clone()],
        PipelineAggSpec::BucketScript(s) => s.buckets_path.values().cloned().collect(),
        PipelineAggSpec::BucketSelector(s) => s.buckets_path.values().cloned().collect(),
        PipelineAggSpec::BucketSort(_) => Vec::new(),
    }
}

/// Splits a path into element names the way the reference does: `>` separates elements, a
/// bracket key or (on the last element) a dotted metric name is not part of the name.
fn element_names(path: &str) -> Vec<&str> {
    let parts: Vec<&str> = path.split('>').collect();
    let last = parts.len() - 1;
    parts
        .into_iter()
        .enumerate()
        .map(|(i, part)| {
            let cut = part.find('[').unwrap_or(part.len());
            let name = &part[..cut];
            if i == last && cut == part.len() {
                name.split('.').next().unwrap_or(name)
            } else {
                name
            }
        })
        .collect()
}

/// `None` when the path points at something that exists, else the error text.
fn resolve_path(tree: &AggTree, path: &str) -> Option<String> {
    if path == "_count" || path == "_key" {
        return None;
    }
    let names = element_names(path);
    let first = names[0];
    let Some(mut current) = tree.aggs.get(first).filter(|s| !is_pipeline(s)) else {
        return if tree.aggs.get(first).is_some_and(is_pipeline) {
            None
        } else {
            Some(format!("No aggregation found for path [{path}]"))
        };
    };
    for (i, name) in names.iter().enumerate().skip(1) {
        let last = i == names.len() - 1;
        if last && (name.eq_ignore_ascii_case("_key") || *name == "_count") {
            break;
        }
        match current.sub_aggs.aggs.get(*name) {
            Some(sub) if !is_pipeline(sub) => current = sub,
            Some(_) if last => break,
            _ => {
                return Some(format!("No aggregation [{name}] found for path [{path}]"));
            }
        }
    }
    None
}

fn is_pipeline(spec: &AggSpec) -> bool {
    matches!(spec.kind, AggKind::Pipeline(_))
}

fn parent_must_be_sequential(
    kind: &str,
    name: &str,
    parent: Option<&AggSpec>,
    errors: &mut Vec<String>,
) {
    match parent.map(|p| &p.kind) {
        None => errors.push(format!(
            "{kind} aggregation [{name}] must have a histogram, date_histogram or auto_date_histogram as parent but doesn't have a parent"
        )),
        Some(AggKind::Histogram(h)) => {
            if h.min_doc_count != 0 {
                errors.push(format!(
                    "parent histogram of {kind} aggregation [{name}] must have min_doc_count of 0"
                ));
            }
        }
        Some(AggKind::DateHistogram(h)) => {
            if h.min_doc_count != 0 {
                errors.push(format!(
                    "parent histogram of {kind} aggregation [{name}] must have min_doc_count of 0"
                ));
            }
        }
        Some(AggKind::AutoDateHistogram(_)) => {}
        Some(_) => errors.push(format!(
            "{kind} aggregation [{name}] must have a histogram, date_histogram or auto_date_histogram as parent"
        )),
    }
}

fn validate_one(
    name: &str,
    pipe: &PipelineAggSpec,
    siblings: &AggTree,
    parent: Option<&AggSpec>,
    errors: &mut Vec<String>,
) {
    match pipe {
        PipelineAggSpec::Derivative(_) => {
            parent_must_be_sequential("derivative", name, parent, errors);
        }
        PipelineAggSpec::CumulativeSum(_) => {
            parent_must_be_sequential("cumulative_sum", name, parent, errors);
        }
        PipelineAggSpec::SerialDiff(_) => {
            parent_must_be_sequential("serial_diff", name, parent, errors);
        }
        PipelineAggSpec::MovingFn(s) => {
            let kind = if s.legacy_moving_avg {
                "moving_avg"
            } else {
                "moving_fn"
            };
            parent_must_be_sequential(kind, name, parent, errors);
        }
        PipelineAggSpec::BucketSort(s) => {
            if parent.is_none() {
                errors.push(format!(
                    "bucket_sort aggregation [{name}] must be declared inside of another aggregation"
                ));
            }
            if s.sort.is_empty() && s.size.is_none() && s.from == 0 {
                errors.push(format!(
                    "[{name}] is configured to perform nothing. Please set either of [sort, size, from] to use bucket_sort"
                ));
            }
        }
        PipelineAggSpec::BucketScript(_) => {
            if parent.is_none() {
                errors.push(format!(
                    "bucket_script aggregation [{name}] must be declared inside of another aggregation"
                ));
            }
        }
        PipelineAggSpec::BucketSelector(_) => {
            if parent.is_none() {
                errors.push(format!(
                    "bucket_selector aggregation [{name}] must be declared inside of another aggregation"
                ));
            }
        }
        _ => {
            for path in bucket_paths(pipe) {
                let first = path.split(['>', '.']).next().unwrap_or("");
                let found = siblings.aggs.get(first).filter(|s| !is_pipeline(s));
                if found.is_none() {
                    errors.push(format!(
                        "buckets_path aggregation does not exist for aggregation [{name}]: {path}"
                    ));
                    return;
                }
            }
        }
    }
}
