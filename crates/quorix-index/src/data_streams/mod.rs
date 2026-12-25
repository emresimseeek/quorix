//! Data streams naming, template requirement validation, timestamp validation, and rollover
//! condition evaluation.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{ClusterState, DataStreamSpec, QuorixError, QuorixResult};

use crate::mapping::{parse_explicit_date_epoch_millis, parse_explicit_date_str};
use crate::templates::{ResolvedTemplate, resolve_template};

/// Formats a backing index name as `.ds-<stream_name>-000001` (6-digit zero-padded
/// generation, matching OpenSearch 3.10.1 data stream backing index naming).
///
/// `epoch_ms` is retained for API compatibility but is not embedded in the name.
#[must_use]
pub fn format_backing_index_name(stream_name: &str, _epoch_ms: i64, generation: u64) -> String {
    format!(".ds-{stream_name}-{generation:06}")
}

/// Computes the next rollover index name for a write alias by incrementing the trailing numeric
/// suffix (e.g., `logs-000001` -> `logs-000002`).
///
/// Matches OpenSearch 3.10.1 behavior: requires a `-<digits>` suffix and preserves zero-padding
/// width (at least 6 digits).
pub fn format_rollover_alias_index_name(old_index: &str) -> QuorixResult<String> {
    let Some(dash_pos) = old_index.rfind('-') else {
        return Err(QuorixError::IllegalArgument {
            reason: format!("index name [{old_index}] does not match pattern '^.*-\\d+$'"),
        });
    };
    let (prefix, suffix_with_dash) = old_index.split_at(dash_pos);
    let digits = &suffix_with_dash[1..];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(QuorixError::IllegalArgument {
            reason: format!("index name [{old_index}] does not match pattern '^.*-\\d+$'"),
        });
    }
    let current: u64 = digits.parse().map_err(|_| QuorixError::IllegalArgument {
        reason: format!("rollover suffix [{digits}] in index [{old_index}] overflows u64"),
    })?;
    let next = current
        .checked_add(1)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("rollover suffix [{digits}] in index [{old_index}] overflows u64"),
        })?;
    let width = digits.len().max(6);
    Ok(format!("{prefix}-{next:0width$}"))
}

/// Validates that a matching composable `_index_template` with a `data_stream` block exists for
/// `name`.
///
/// Returns `(resolved_template, data_stream_spec)` or `400 illegal_argument_exception` if no
/// matching composable template has `data_stream` configured.
pub fn validate_data_stream_template(
    state: &ClusterState,
    name: &str,
) -> QuorixResult<(ResolvedTemplate, DataStreamSpec)> {
    let Some(resolved) = resolve_template(state, name) else {
        return Err(QuorixError::IllegalArgument {
            reason: format!("no matching index template found for data stream [{name}]"),
        });
    };
    let Some(ds_spec) = resolved.data_stream.clone() else {
        let tpl_name = resolved.source_name.as_deref().unwrap_or("legacy");
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "matching index template [{tpl_name}] for data stream [{name}] does not have data_stream enabled"
            ),
        });
    };
    Ok((resolved, ds_spec))
}

/// Parses an OpenSearch duration string (e.g., `"500ms"`, `"10s"`, `"5m"`, `"1h"`, `"7d"`, `"2w"`)
/// into milliseconds.
pub fn parse_duration_ms(raw: &str) -> QuorixResult<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(QuorixError::Parsing {
            reason: "failed to parse duration value: empty string".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    let split = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let (num_str, unit_str) = s.split_at(split);
    if num_str.is_empty() {
        return Err(QuorixError::Parsing {
            reason: format!("failed to parse duration value [{raw}]"),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    let multiplier_ms: f64 = match unit_str.trim().to_ascii_lowercase().as_str() {
        "ms" => 1.0,
        "s" | "" => 1_000.0,
        "m" => 60_000.0,
        "h" => 3_600_000.0,
        "d" => 86_400_000.0,
        "w" => 604_800_000.0,
        other => {
            return Err(QuorixError::Parsing {
                reason: format!("unknown duration unit [{other}] in [{raw}]"),
                line: None,
                col: None,
                caused_by: None,
            });
        }
    };
    let val: f64 = num_str.parse().map_err(|_| QuorixError::Parsing {
        reason: format!("failed to parse duration value [{raw}]"),
        line: None,
        col: None,
        caused_by: None,
    })?;
    if !val.is_finite() || val < 0.0 {
        return Err(QuorixError::IllegalArgument {
            reason: format!("duration value [{raw}] must be non-negative"),
        });
    }
    let ms = (val * multiplier_ms).round();
    if ms > u64::MAX as f64 {
        return Err(QuorixError::IllegalArgument {
            reason: format!("duration value [{raw}] overflows u64 milliseconds"),
        });
    }
    Ok(ms as u64)
}

/// Parses an OpenSearch byte size string (e.g., `"512b"`, `"10kb"`, `"50mb"`, `"1gb"`, `"1tb"`)
/// into bytes.
pub fn parse_byte_size(raw: &str) -> QuorixResult<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(QuorixError::Parsing {
            reason: "failed to parse byte size value: empty string".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    let split = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let (num_str, unit_str) = s.split_at(split);
    if num_str.is_empty() {
        return Err(QuorixError::Parsing {
            reason: format!("failed to parse byte size value [{raw}]"),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    let multiplier: f64 = match unit_str.trim().to_ascii_lowercase().as_str() {
        "b" | "" => 1.0,
        "k" | "kb" => 1_024.0,
        "m" | "mb" => 1_024.0 * 1_024.0,
        "g" | "gb" => 1_024.0 * 1_024.0 * 1_024.0,
        "t" | "tb" => 1_024.0 * 1_024.0 * 1_024.0 * 1_024.0,
        "p" | "pb" => 1_024.0 * 1_024.0 * 1_024.0 * 1_024.0 * 1_024.0,
        other => {
            return Err(QuorixError::Parsing {
                reason: format!("unknown byte size unit [{other}] in [{raw}]"),
                line: None,
                col: None,
                caused_by: None,
            });
        }
    };
    let val: f64 = num_str.parse().map_err(|_| QuorixError::Parsing {
        reason: format!("failed to parse byte size value [{raw}]"),
        line: None,
        col: None,
        caused_by: None,
    })?;
    if !val.is_finite() || val < 0.0 {
        return Err(QuorixError::IllegalArgument {
            reason: format!("byte size value [{raw}] must be non-negative"),
        });
    }
    let bytes = (val * multiplier).round();
    if bytes > u64::MAX as f64 {
        return Err(QuorixError::IllegalArgument {
            reason: format!("byte size value [{raw}] overflows u64 bytes"),
        });
    }
    Ok(bytes as u64)
}

/// Parsed rollover `conditions` object for `POST /{target}/_rollover`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RolloverConditions {
    /// Original `max_age` string and parsed millisecond threshold.
    pub max_age: Option<(String, u64)>,
    /// Minimum document count threshold (`max_docs`).
    pub max_docs: Option<u64>,
    /// Original `max_size` string and parsed byte threshold.
    pub max_size: Option<(String, u64)>,
    /// Original `max_primary_shard_size` string and parsed byte threshold.
    pub max_primary_shard_size: Option<(String, u64)>,
}

impl RolloverConditions {
    /// Returns `true` when no rollover conditions were specified (unconditional rollover).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.max_age.is_none()
            && self.max_docs.is_none()
            && self.max_size.is_none()
            && self.max_primary_shard_size.is_none()
    }

    /// Returns `true` when any condition requires shard-level document or byte statistics.
    #[must_use]
    pub const fn needs_shard_stats(&self) -> bool {
        self.max_docs.is_some() || self.max_size.is_some() || self.max_primary_shard_size.is_some()
    }
}

/// Observed metrics for the current write index evaluated against [`RolloverConditions`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RolloverIndexStats {
    /// Elapsed age since the write index was created, in milliseconds.
    pub age_ms: u64,
    /// Current document count in the write index.
    pub docs: u64,
    /// Total store size across primary shards in bytes.
    pub size_bytes: u64,
    /// Largest single primary shard store size in bytes.
    pub max_primary_shard_size_bytes: u64,
}

/// Evaluation outcome for [`evaluate_rollover_conditions`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RolloverEvalResult {
    /// `true` if the target should roll over (unconditional or any condition met).
    pub should_rollover: bool,
    /// Per-condition boolean results matching OpenSearch's `conditions` response map.
    pub conditions: BTreeMap<String, bool>,
}

/// Evaluates `conditions` against `stats` using OpenSearch OR semantics:
/// if no conditions are supplied, `should_rollover` is `true`; otherwise it is `true` iff at
/// least one condition is satisfied (`>=`).
#[must_use]
pub fn evaluate_rollover_conditions(
    conditions: &RolloverConditions,
    stats: &RolloverIndexStats,
) -> RolloverEvalResult {
    let mut map = BTreeMap::new();
    if let Some((raw, threshold_ms)) = &conditions.max_age {
        map.insert(format!("[max_age: {raw}]"), stats.age_ms >= *threshold_ms);
    }
    if let Some(threshold_docs) = conditions.max_docs {
        map.insert(
            format!("[max_docs: {threshold_docs}]"),
            stats.docs >= threshold_docs,
        );
    }
    if let Some((raw, threshold_bytes)) = &conditions.max_size {
        map.insert(
            format!("[max_size: {raw}]"),
            stats.size_bytes >= *threshold_bytes,
        );
    }
    if let Some((raw, threshold_bytes)) = &conditions.max_primary_shard_size {
        map.insert(
            format!("[max_primary_shard_size: {raw}]"),
            stats.max_primary_shard_size_bytes >= *threshold_bytes,
        );
    }
    let should_rollover = if map.is_empty() {
        true
    } else {
        map.values().any(|&met| met)
    };
    RolloverEvalResult {
        should_rollover,
        conditions: map,
    }
}

/// Validates a string timestamp value against OpenSearch strict/ISO-8601 date formats or epoch
/// string formats.
#[must_use]
pub fn is_valid_timestamp_str(value: &str) -> bool {
    parse_explicit_date_str(value).is_some() || parse_explicit_date_epoch_millis(value).is_some()
}

/// Validates a signed integer epoch timestamp value (epoch milliseconds).
#[must_use]
pub fn is_valid_timestamp_i64(value: i64) -> bool {
    parse_explicit_date_epoch_millis(&value.to_string()).is_some()
}
