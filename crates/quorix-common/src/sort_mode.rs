//! How the several values of one document become its sort key.

use serde::{Deserialize, Serialize};

/// Aggregation mode applied when a sorted field has multiple values per document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SortMode {
    /// Select the minimum value (the default of an ascending sort).
    Min,
    /// Select the maximum value (the default of a descending sort).
    Max,
    /// Sum of all values (numeric multi-value sorts).
    Sum,
    /// Average of all values (used by `_geo_distance` and numeric multi-value sorts).
    Avg,
    /// Median of all values (used by `_geo_distance` and numeric multi-value sorts).
    Median,
}

/// Reduces the values of one document to the sort key of `mode`, rounding like OpenSearch does
/// for integer columns.
#[must_use]
pub fn reduce_i64(vals: &[i64], mode: SortMode) -> Option<i64> {
    if vals.is_empty() {
        return None;
    }
    let round_half_up = |x: f64| (x + 0.5).floor() as i64;
    match mode {
        SortMode::Min => vals.iter().copied().min(),
        SortMode::Max => vals.iter().copied().max(),
        SortMode::Sum => Some(vals.iter().fold(0_i64, |acc, &v| acc.wrapping_add(v))),
        SortMode::Avg => {
            let total = vals.iter().fold(0_i64, |acc, &v| acc.wrapping_add(v));
            Some(if vals.len() > 1 {
                round_half_up(total as f64 / vals.len() as f64)
            } else {
                total
            })
        }
        SortMode::Median => {
            let mut sorted = vals.to_vec();
            sorted.sort_unstable();
            let mid = sorted.len() / 2;
            Some(if sorted.len() % 2 == 1 {
                sorted[mid]
            } else {
                round_half_up((sorted[mid - 1] as f64 + sorted[mid] as f64) / 2.0)
            })
        }
    }
}

/// [`reduce_i64`] for unsigned columns.
#[must_use]
pub fn reduce_u64(vals: &[u64], mode: SortMode) -> Option<u64> {
    if vals.is_empty() {
        return None;
    }
    match mode {
        SortMode::Min => vals.iter().copied().min(),
        SortMode::Max => vals.iter().copied().max(),
        SortMode::Sum => Some(vals.iter().fold(0_u64, |acc, &v| acc.wrapping_add(v))),
        // OpenSearch adds in 64 bits, wrapping, and divides the wrapped sum.
        SortMode::Avg => {
            let total = vals.iter().fold(0_u64, |acc, &v| acc.wrapping_add(v));
            let count = vals.len() as u64;
            if count == 1 {
                return Some(total);
            }
            let (quotient, rest) = (total / count, total % count);
            Some(quotient + (rest as f64 / count as f64 + 0.5).floor() as u64)
        }
        SortMode::Median => {
            let mut sorted = vals.to_vec();
            sorted.sort_unstable();
            let mid = sorted.len() / 2;
            Some(if sorted.len() % 2 == 1 {
                sorted[mid]
            } else {
                let total = sorted[mid - 1].wrapping_add(sorted[mid]);
                (total >> 1) + (total & 1)
            })
        }
    }
}

/// Picks one boolean of a document: `min` is the smallest value, every other mode the largest.
#[must_use]
pub fn reduce_bool(vals: &[bool], mode: SortMode) -> Option<bool> {
    match mode {
        SortMode::Min => vals.iter().copied().min(),
        _ => vals.iter().copied().max(),
    }
}

fn sum_ascending(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return vals.iter().sum();
    }
    let mut sorted = vals.to_vec();
    sorted.sort_unstable_by(|a, b| a.total_cmp(b));
    sorted.iter().sum()
}

/// [`reduce_i64`] for floating point columns and distances, which are not rounded.
#[must_use]
pub fn reduce_f64(vals: &[f64], mode: SortMode) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    match mode {
        SortMode::Min => vals.iter().copied().min_by(|a, b| a.total_cmp(b)),
        SortMode::Max => vals.iter().copied().max_by(|a, b| a.total_cmp(b)),
        // Lucene adds the values in the order a column stores them: ascending.
        SortMode::Sum => Some(sum_ascending(vals)),
        SortMode::Avg => Some(sum_ascending(vals) / (vals.len() as f64)),
        SortMode::Median => {
            let mut sorted = vals.to_vec();
            sorted.sort_unstable_by(|a, b| a.total_cmp(b));
            let mid = sorted.len() / 2;
            if sorted.len() % 2 == 1 {
                Some(sorted[mid])
            } else {
                Some((sorted[mid - 1] + sorted[mid]) * 0.5)
            }
        }
    }
}
