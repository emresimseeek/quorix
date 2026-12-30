//! Single-pass `pulp` SIMD metric aggregation reducers.
//!
//! Supports all 8 core metrics over single- and multi-valued numeric/date/boolean
//! [`ScopedDocValues`] columns:
//! - `avg`, `sum`, `min`, `max`, `value_count`, `stats`, `extended_stats`, `weighted_avg`
//!
//! `extended_stats` uses the numerically stable parallel Chan/Welford algorithm so variance and
//! standard deviation retain `< 1e-9` relative precision even for large-offset distributions
//! such as `1e9 + x` across multiple segments.

use pulp::{Arch, Simd, WithSimd};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, SelectionMask};

use crate::ast::{
    AsString, ExtendedStatsResult, ExtendedStatsSpec, FieldMetricSpec, MetricAggSpec, MetricResult,
    StdDeviationBounds, WeightedAvgSpec, format_optional_value,
};
use crate::cardinality::CardinalityAccumulator;
use crate::percentiles::{PercentileRanksAccumulator, PercentilesAccumulator};
use crate::traits::{MetricAccumulator, SegmentAggregator};

/// Returns the default `pulp::Arch` dispatcher for this crate.
///
/// Under Miri, unconditionally returns [`Arch::Scalar`] so verification stays deterministic.
#[must_use]
#[inline]
pub fn default_simd_arch() -> Arch {
    #[cfg(miri)]
    {
        Arch::Scalar
    }
    #[cfg(not(miri))]
    {
        Arch::new()
    }
}

/// Computes the sum of `values` using runtime-dispatched `pulp::WithSimd`.
#[must_use]
#[inline]
pub fn simd_sum_f64(values: &[f64]) -> f64 {
    simd_sum_f64_with_arch(values, default_simd_arch())
}

/// Computes the sum of `values` using an explicit [`pulp::Arch`].
#[must_use]
#[inline]
pub fn simd_sum_f64_with_arch(values: &[f64], arch: Arch) -> f64 {
    arch.dispatch(SumF64Kernel { values })
}

struct SumF64Kernel<'a> {
    values: &'a [f64],
}

impl WithSimd for SumF64Kernel<'_> {
    type Output = f64;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (head, tail) = S::as_simd_f64s(self.values);
        let mut acc = simd.splat_f64s(0.0);
        for &v in head {
            acc = simd.add_f64s(acc, v);
        }
        let mut sum = simd.reduce_sum_f64s(acc);
        for &v in tail {
            sum += v;
        }
        sum
    }
}

/// Computes `(min, max)` of a non-empty `values` slice using runtime-dispatched `pulp::WithSimd`.
#[must_use]
#[inline]
pub fn simd_min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    simd_min_max_f64_with_arch(values, default_simd_arch())
}

/// Computes `(min, max)` of a non-empty `values` slice using an explicit [`pulp::Arch`].
#[must_use]
#[inline]
pub fn simd_min_max_f64_with_arch(values: &[f64], arch: Arch) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }
    Some(arch.dispatch(MinMaxF64Kernel { values }))
}

struct MinMaxF64Kernel<'a> {
    values: &'a [f64],
}

impl WithSimd for MinMaxF64Kernel<'_> {
    type Output = (f64, f64);

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (head, tail) = S::as_simd_f64s(self.values);
        let mut vmin = simd.splat_f64s(f64::INFINITY);
        let mut vmax = simd.splat_f64s(f64::NEG_INFINITY);
        for &v in head {
            vmin = simd.min_f64s(vmin, v);
            vmax = simd.max_f64s(vmax, v);
        }
        let mut min_val = simd.reduce_min_f64s(vmin);
        let mut max_val = simd.reduce_max_f64s(vmax);
        for &v in tail {
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
        }
        (min_val, max_val)
    }
}

/// Computes `(sum, min, max)` of a non-empty `values` slice in a single SIMD pass.
#[must_use]
#[inline]
pub fn simd_sum_min_max_f64(values: &[f64]) -> Option<(f64, f64, f64)> {
    simd_sum_min_max_f64_with_arch(values, default_simd_arch())
}

/// Computes `(sum, min, max)` using an explicit [`pulp::Arch`].
#[must_use]
#[inline]
pub fn simd_sum_min_max_f64_with_arch(values: &[f64], arch: Arch) -> Option<(f64, f64, f64)> {
    if values.is_empty() {
        return None;
    }
    Some(arch.dispatch(SumMinMaxF64Kernel { values }))
}

struct SumMinMaxF64Kernel<'a> {
    values: &'a [f64],
}

impl WithSimd for SumMinMaxF64Kernel<'_> {
    type Output = (f64, f64, f64);

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (head, tail) = S::as_simd_f64s(self.values);
        let mut vsum = simd.splat_f64s(0.0);
        let mut vmin = simd.splat_f64s(f64::INFINITY);
        let mut vmax = simd.splat_f64s(f64::NEG_INFINITY);
        for &v in head {
            vsum = simd.add_f64s(vsum, v);
            vmin = simd.min_f64s(vmin, v);
            vmax = simd.max_f64s(vmax, v);
        }
        let mut sum = simd.reduce_sum_f64s(vsum);
        let mut min_val = simd.reduce_min_f64s(vmin);
        let mut max_val = simd.reduce_max_f64s(vmax);
        for &v in tail {
            sum += v;
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
        }
        (sum, min_val, max_val)
    }
}

/// Computes `(sum(values[i] * weights[i]), sum(weights[i]))` in a single SIMD pass.
#[must_use]
#[inline]
pub fn simd_weighted_sum_f64(values: &[f64], weights: &[f64]) -> (f64, f64) {
    debug_assert_eq!(values.len(), weights.len());
    simd_weighted_sum_f64_with_arch(values, weights, default_simd_arch())
}

/// Computes `(weighted_sum, weight_sum)` using an explicit [`pulp::Arch`].
#[must_use]
#[inline]
pub fn simd_weighted_sum_f64_with_arch(values: &[f64], weights: &[f64], arch: Arch) -> (f64, f64) {
    debug_assert_eq!(values.len(), weights.len());
    arch.dispatch(WeightedSumF64Kernel { values, weights })
}

struct WeightedSumF64Kernel<'a> {
    values: &'a [f64],
    weights: &'a [f64],
}

impl WithSimd for WeightedSumF64Kernel<'_> {
    type Output = (f64, f64);

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let len = self.values.len().min(self.weights.len());
        let (v_head, v_tail) = S::as_simd_f64s(&self.values[..len]);
        let (w_head, w_tail) = S::as_simd_f64s(&self.weights[..len]);
        let mut v_weighted = simd.splat_f64s(0.0);
        let mut v_weight = simd.splat_f64s(0.0);
        for (&v, &w) in v_head.iter().zip(w_head) {
            v_weighted = simd.mul_add_f64s(v, w, v_weighted);
            v_weight = simd.add_f64s(v_weight, w);
        }
        let mut weighted_sum = simd.reduce_sum_f64s(v_weighted);
        let mut weight_sum = simd.reduce_sum_f64s(v_weight);
        for (&v, &w) in v_tail.iter().zip(w_tail) {
            weighted_sum += v * w;
            weight_sum += w;
        }
        (weighted_sum, weight_sum)
    }
}

/// Numerically stable parallel Chan/Welford running moments accumulator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WelfordState {
    /// Total count of values observed.
    pub count: u64,
    /// Compensated running sum of raw values (`sum(x_i)`).
    pub sum: f64,
    /// Running correction of [`Self::sum`].
    sum_delta: f64,
    /// Compensated running sum of squared raw values (`sum(x_i^2)`).
    pub sum_of_squares: f64,
    /// Running correction of [`Self::sum_of_squares`].
    squares_delta: f64,
    /// Running minimum (`f64::INFINITY` when `count == 0`).
    pub min: f64,
    /// Running maximum (`f64::NEG_INFINITY` when `count == 0`).
    pub max: f64,
}

impl Default for WelfordState {
    fn default() -> Self {
        Self::new()
    }
}

/// One step of Kahan summation; a non-finite value is added to the tally as is.
#[inline]
pub(crate) fn kahan_add(sum: &mut f64, delta: &mut f64, value: f64) {
    if !value.is_finite() {
        *sum += value;
    }
    if sum.is_finite() {
        let corrected = value + *delta;
        let updated = *sum + corrected;
        *delta = corrected - (updated - *sum);
        *sum = updated;
    }
}

/// Adds a sum and the compensation that it still owes.
fn add_compensated(sum: &mut f64, delta: &mut f64, other_sum: f64, other_delta: f64) {
    kahan_add(sum, delta, other_sum);
    if other_delta.is_finite() {
        kahan_add(sum, delta, other_delta);
    }
}

impl WelfordState {
    /// Creates an empty [`WelfordState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            sum: 0.0,
            sum_delta: 0.0,
            sum_of_squares: 0.0,
            squares_delta: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Mean of the observations (`sum / count`), `NaN` when empty.
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.sum / (self.count as f64)
    }

    /// Updates the running state with a single observation `x`.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        kahan_add(&mut self.sum, &mut self.sum_delta, x);
        kahan_add(&mut self.sum_of_squares, &mut self.squares_delta, x * x);
        if x < self.min {
            self.min = x;
        }
        if x > self.max {
            self.max = x;
        }
    }

    /// Updates the running state with `repeat` identical observations of `x` (used for `missing`).
    #[inline]
    pub fn push_repeated(&mut self, x: f64, repeat: u64) {
        for _ in 0..repeat {
            self.push(x);
        }
    }

    /// Updates the running state from a slice of values.
    #[inline]
    pub fn push_slice(&mut self, values: &[f64]) {
        for &x in values {
            self.push(x);
        }
    }

    /// Merges `other` into `self`, adding its sums like OpenSearch does when shard results meet.
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = *other;
            return;
        }
        self.count += other.count;
        kahan_add(&mut self.sum, &mut self.sum_delta, other.sum);
        kahan_add(
            &mut self.sum_of_squares,
            &mut self.squares_delta,
            other.sum_of_squares,
        );
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
    }

    /// Returns population variance (`(sum_of_squares - sum^2 / count) / count`), or `None` when
    /// `count == 0`.
    #[must_use]
    pub fn variance_population(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(clamp_variance(self.moment_variance(self.count as f64)))
        }
    }

    /// Returns sample variance (divided by `count - 1`), or `None` when `count < 2`.
    #[must_use]
    pub fn variance_sampling(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else if self.count == 1 {
            // A single value has no sample variance; the reference reports NaN.
            Some(f64::NAN)
        } else {
            Some(clamp_variance(
                self.moment_variance((self.count - 1) as f64),
            ))
        }
    }

    /// Raw-moment variance over `divisor`; overflowed moments surface as `NaN` like in
    /// OpenSearch.
    #[inline]
    fn moment_variance(&self, divisor: f64) -> f64 {
        (self.sum_of_squares - (self.sum * self.sum) / (self.count as f64)) / divisor
    }
}

/// Clamps rounding noise below zero while keeping `NaN` (overflowed moments) visible.
#[inline]
fn clamp_variance(v: f64) -> f64 {
    if v.is_nan() { v } else { v.max(0.0) }
}

/// Accumulator for `avg`.
#[derive(Debug, Clone)]
pub struct AvgAccumulator {
    spec: FieldMetricSpec,
    sum: f64,
    sum_delta: f64,
    count: u64,
    is_date: Render,
}

impl AvgAccumulator {
    /// Creates a new [`AvgAccumulator`].
    #[must_use]
    pub const fn new(spec: FieldMetricSpec) -> Self {
        Self {
            spec,
            sum: 0.0,
            sum_delta: 0.0,
            count: 0,
            is_date: Render::Plain,
        }
    }
}

impl MetricAccumulator for AvgAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        self.is_date.absorb(&other.is_date);
        kahan_add(&mut self.sum, &mut self.sum_delta, other.sum);
        self.count += other.count;
    }

    fn finalize(&self) -> Self::Output {
        let value = if self.count == 0 {
            None
        } else {
            Some(self.sum / (self.count as f64))
        };
        let value_as_string =
            format_metric_value(value, self.spec.format.as_deref(), &self.is_date);
        MetricResult::Single {
            value,
            value_as_string,
        }
    }

    fn estimated_bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64
    }
}

/// Accumulator for `sum`.
#[derive(Debug, Clone)]
pub struct SumAccumulator {
    spec: FieldMetricSpec,
    sum: f64,
    sum_delta: f64,
    is_date: Render,
}

impl SumAccumulator {
    /// Creates a new [`SumAccumulator`].
    #[must_use]
    pub const fn new(spec: FieldMetricSpec) -> Self {
        Self {
            spec,
            sum: 0.0,
            sum_delta: 0.0,
            is_date: Render::Plain,
        }
    }
}

impl MetricAccumulator for SumAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        self.is_date.absorb(&other.is_date);
        kahan_add(&mut self.sum, &mut self.sum_delta, other.sum);
    }

    fn finalize(&self) -> Self::Output {
        let value = Some(self.sum);
        let value_as_string =
            format_metric_value(value, self.spec.format.as_deref(), &self.is_date);
        MetricResult::Single {
            value,
            value_as_string,
        }
    }

    fn estimated_bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64
    }
}

/// How a numeric Doc Values column renders its unformatted `*_as_string` companion value.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) enum Render {
    /// No companion string without an explicit `format`.
    #[default]
    Plain,
    /// `date` column with the mapped format (`strict_date_optional_time` when `None`).
    Date(Option<std::sync::Arc<str>>),
    /// `boolean` column (`true` for any non-zero value).
    Bool,
    /// `unsigned_long` column (Java `Double.toString` layout).
    Unsigned,
}

impl Render {
    /// Picks the rendering for a column kind and its mapped date format; decided once per column.
    pub(crate) fn for_column(kind: ColumnKind, date_format: Option<&str>) -> Self {
        match kind {
            ColumnKind::DateMillis => Self::Date(date_format.map(std::sync::Arc::from)),
            ColumnKind::Boolean => Self::Bool,
            ColumnKind::NumericU64 => Self::Unsigned,
            _ => Self::Plain,
        }
    }

    /// Adopts `other` unless a rendering (or a date format) is already known.
    pub(crate) fn absorb(&mut self, other: &Self) {
        match (&*self, other) {
            (Self::Plain, _) | (Self::Date(None), Self::Date(Some(_))) => *self = other.clone(),
            _ => {}
        }
    }
}

#[inline]
pub(crate) fn format_metric_value(
    value: Option<f64>,
    format: Option<&str>,
    render: &Render,
) -> Option<String> {
    if format.is_some() && !matches!(render, Render::Date(_)) {
        return format_optional_value(value, format);
    }
    let v = value?;
    match render {
        Render::Plain => None,
        Render::Date(fmt) => Some(
            format
                .or(fmt.as_deref())
                .map(|f| f.split("||").next().unwrap_or(f).trim())
                .and_then(|f| quorix_index::format_epoch_millis_with_format(v as i64, f))
                .unwrap_or_else(|| {
                    crate::histogram::format_epoch_millis(v as i64, &jiff::tz::TimeZone::UTC)
                }),
        ),
        Render::Bool => Some(if v != 0.0 { "true" } else { "false" }.to_owned()),
        Render::Unsigned => Some(quorix_painless::stdlib_math::java_double_to_string(v)),
    }
}

/// `stats` companions: dates render as strings, `boolean` as a JSON boolean and `unsigned_long`
/// as a JSON number, like OpenSearch.
#[inline]
pub(crate) fn format_stats_value(
    value: Option<f64>,
    format: Option<&str>,
    render: &Render,
) -> Option<AsString> {
    match render {
        Render::Bool if format.is_none() => value.map(|v| AsString::Bool(v != 0.0)),
        Render::Unsigned if format.is_none() => value.map(AsString::Number),
        _ => format_metric_value(value, format, render).map(AsString::Text),
    }
}

/// Accumulator for `min`.
#[derive(Debug, Clone)]
pub struct MinAccumulator {
    spec: FieldMetricSpec,
    min: f64,
    count: u64,
    is_date: Render,
}

impl MinAccumulator {
    /// Creates a new [`MinAccumulator`].
    #[must_use]
    pub const fn new(spec: FieldMetricSpec) -> Self {
        Self {
            spec,
            min: f64::INFINITY,
            count: 0,
            is_date: Render::Plain,
        }
    }
}

impl MetricAccumulator for MinAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        self.is_date.absorb(&other.is_date);
        if other.count > 0 {
            if self.count == 0 || other.min < self.min {
                self.min = other.min;
            }
            self.count += other.count;
        }
    }

    fn finalize(&self) -> Self::Output {
        let value = (self.count > 0).then_some(self.min);
        let value_as_string =
            format_metric_value(value, self.spec.format.as_deref(), &self.is_date);
        MetricResult::Single {
            value,
            value_as_string,
        }
    }

    fn estimated_bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64
    }
}

/// Accumulator for `max`.
#[derive(Debug, Clone)]
pub struct MaxAccumulator {
    spec: FieldMetricSpec,
    max: f64,
    count: u64,
    is_date: Render,
}

impl MaxAccumulator {
    /// Creates a new [`MaxAccumulator`].
    #[must_use]
    pub const fn new(spec: FieldMetricSpec) -> Self {
        Self {
            spec,
            max: f64::NEG_INFINITY,
            count: 0,
            is_date: Render::Plain,
        }
    }
}

impl MetricAccumulator for MaxAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        self.is_date.absorb(&other.is_date);
        if other.count > 0 {
            if self.count == 0 || other.max > self.max {
                self.max = other.max;
            }
            self.count += other.count;
        }
    }

    fn finalize(&self) -> Self::Output {
        let value = (self.count > 0).then_some(self.max);
        let value_as_string =
            format_metric_value(value, self.spec.format.as_deref(), &self.is_date);
        MetricResult::Single {
            value,
            value_as_string,
        }
    }

    fn estimated_bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64
    }
}

/// Accumulator for `value_count`.
#[derive(Debug, Clone)]
pub struct ValueCountAccumulator {
    spec: FieldMetricSpec,
    count: u64,
}

impl ValueCountAccumulator {
    /// Creates a new [`ValueCountAccumulator`].
    #[must_use]
    pub const fn new(spec: FieldMetricSpec) -> Self {
        Self { spec, count: 0 }
    }
}

impl MetricAccumulator for ValueCountAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        self.count += other.count;
    }

    fn finalize(&self) -> Self::Output {
        MetricResult::ValueCount { value: self.count }
    }

    fn estimated_bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64
    }
}

/// Accumulator for `stats`.
#[derive(Debug, Clone)]
pub struct StatsAccumulator {
    spec: FieldMetricSpec,
    count: u64,
    sum: f64,
    sum_delta: f64,
    min: f64,
    max: f64,
    is_date: Render,
}

impl StatsAccumulator {
    /// Creates a new [`StatsAccumulator`].
    #[must_use]
    pub const fn new(spec: FieldMetricSpec) -> Self {
        Self {
            spec,
            count: 0,
            sum: 0.0,
            sum_delta: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            is_date: Render::Plain,
        }
    }
}

impl MetricAccumulator for StatsAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        self.is_date.absorb(&other.is_date);
        if other.count > 0 {
            if self.count == 0 {
                self.min = other.min;
                self.max = other.max;
            } else {
                if other.min < self.min {
                    self.min = other.min;
                }
                if other.max > self.max {
                    self.max = other.max;
                }
            }
            self.count += other.count;
            kahan_add(&mut self.sum, &mut self.sum_delta, other.sum);
        }
    }

    fn finalize(&self) -> Self::Output {
        let fmt = self.spec.format.as_deref();
        if self.count == 0 {
            return MetricResult::Stats {
                count: 0,
                min: None,
                max: None,
                avg: None,
                sum: 0.0,
                min_as_string: None,
                max_as_string: None,
                avg_as_string: None,
                sum_as_string: format_optional_value(Some(0.0), fmt).map(AsString::from),
            };
        }
        let min = Some(self.min);
        let max = Some(self.max);
        let avg = Some(self.sum / (self.count as f64));
        MetricResult::Stats {
            count: self.count,
            min,
            max,
            avg,
            sum: self.sum,
            min_as_string: format_stats_value(min, fmt, &self.is_date),
            max_as_string: format_stats_value(max, fmt, &self.is_date),
            avg_as_string: format_stats_value(avg, fmt, &self.is_date),
            sum_as_string: format_stats_value(Some(self.sum), fmt, &self.is_date),
        }
    }

    fn estimated_bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64
    }
}

/// Accumulator for `extended_stats` backed by [`WelfordState`].
#[derive(Debug, Clone)]
pub struct ExtendedStatsAccumulator {
    spec: ExtendedStatsSpec,
    state: WelfordState,
    is_date: Render,
}

impl ExtendedStatsAccumulator {
    /// Creates a new [`ExtendedStatsAccumulator`].
    #[must_use]
    pub const fn new(spec: ExtendedStatsSpec) -> Self {
        Self {
            spec,
            state: WelfordState::new(),
            is_date: Render::Plain,
        }
    }

    /// Returns the underlying [`WelfordState`].
    #[must_use]
    pub const fn state(&self) -> &WelfordState {
        &self.state
    }
}

impl MetricAccumulator for ExtendedStatsAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        self.is_date.absorb(&other.is_date);
        self.state.merge(&other.state);
    }

    fn finalize(&self) -> Self::Output {
        let fmt = self.spec.field_spec.format.as_deref();
        if self.state.count == 0 {
            return MetricResult::ExtendedStats(Box::new(ExtendedStatsResult {
                count: 0,
                min: None,
                max: None,
                avg: None,
                sum: 0.0,
                sum_of_squares: None,
                variance: None,
                variance_population: None,
                variance_sampling: None,
                std_deviation: None,
                std_deviation_population: None,
                std_deviation_sampling: None,
                std_deviation_bounds: StdDeviationBounds::empty(),
                min_as_string: None,
                max_as_string: None,
                avg_as_string: None,
                sum_as_string: format_optional_value(Some(0.0), fmt).map(AsString::from),
                sum_of_squares_as_string: None,
                variance_as_string: None,
                variance_population_as_string: None,
                variance_sampling_as_string: None,
                std_deviation_as_string: None,
                std_deviation_population_as_string: None,
                std_deviation_sampling_as_string: None,
                std_deviation_bounds_as_string: None,
            }));
        }
        let min = Some(self.state.min);
        let max = Some(self.state.max);
        let avg_val = self.state.mean();
        let avg = Some(avg_val);
        let sum = self.state.sum;
        let sum_of_squares = Some(self.state.sum_of_squares);
        let var_pop = self.state.variance_population();
        let var_samp = self.state.variance_sampling();
        let std_pop = var_pop.map(f64::sqrt);
        let std_samp = var_samp.map(f64::sqrt);
        let sigma = self.spec.sigma;
        let upper_pop = std_pop.map(|sd| avg_val + sigma * sd);
        let lower_pop = std_pop.map(|sd| avg_val - sigma * sd);
        let upper_samp = std_samp.map(|sd| avg_val + sigma * sd);
        let lower_samp = std_samp.map(|sd| avg_val - sigma * sd);

        let bounds = StdDeviationBounds {
            upper: upper_pop,
            lower: lower_pop,
            upper_population: upper_pop,
            lower_population: lower_pop,
            upper_sampling: upper_samp,
            lower_sampling: lower_samp,
        };
        // Every statistic renders in the way of the column (a date, a boolean, a whole number),
        // like OpenSearch does.
        let text = |v: Option<f64>| format_stats_value(v, fmt, &self.is_date);
        // Deviations are text also where the others are bare booleans and numbers.
        let as_text = |v| format_metric_value(v, fmt, &self.is_date);
        MetricResult::ExtendedStats(Box::new(ExtendedStatsResult {
            count: self.state.count,
            min,
            max,
            avg,
            sum,
            sum_of_squares,
            variance: var_pop,
            variance_population: var_pop,
            variance_sampling: var_samp,
            std_deviation: std_pop,
            std_deviation_population: std_pop,
            std_deviation_sampling: std_samp,
            std_deviation_bounds: bounds.clone(),
            min_as_string: format_stats_value(min, fmt, &self.is_date),
            max_as_string: format_stats_value(max, fmt, &self.is_date),
            avg_as_string: text(avg),
            sum_as_string: text(Some(sum)),
            sum_of_squares_as_string: text(sum_of_squares),
            variance_as_string: text(var_pop),
            variance_population_as_string: text(var_pop),
            variance_sampling_as_string: text(var_samp),
            std_deviation_as_string: as_text(std_pop),
            std_deviation_population_as_string: as_text(std_pop),
            std_deviation_sampling_as_string: as_text(std_samp),
            std_deviation_bounds_as_string: bounds.as_text(as_text),
        }))
    }

    fn estimated_bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64
    }
}

/// Accumulator for `weighted_avg`.
#[derive(Debug, Clone)]
pub struct WeightedAvgAccumulator {
    spec: WeightedAvgSpec,
    weighted_sum: f64,
    weighted_delta: f64,
    weight_sum: f64,
    weight_delta: f64,
}

impl WeightedAvgAccumulator {
    /// Creates a new [`WeightedAvgAccumulator`].
    #[must_use]
    pub const fn new(spec: WeightedAvgSpec) -> Self {
        Self {
            spec,
            weighted_sum: 0.0,
            weighted_delta: 0.0,
            weight_sum: 0.0,
            weight_delta: 0.0,
        }
    }
}

impl MetricAccumulator for WeightedAvgAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        kahan_add(
            &mut self.weighted_sum,
            &mut self.weighted_delta,
            other.weighted_sum,
        );
        kahan_add(
            &mut self.weight_sum,
            &mut self.weight_delta,
            other.weight_sum,
        );
    }

    fn finalize(&self) -> Self::Output {
        let value = if self.weight_sum == 0.0 {
            None
        } else {
            Some(self.weighted_sum / self.weight_sum)
        };
        let value_as_string = format_optional_value(value, self.spec.format.as_deref());
        MetricResult::Single {
            value,
            value_as_string,
        }
    }

    fn estimated_bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64
    }
}

/// Concrete enum unifying all 8 metric accumulators without dynamic dispatch per value.
#[derive(Debug, Clone)]
pub enum AnyMetricAccumulator {
    /// `avg` accumulator.
    Avg(AvgAccumulator),
    /// `sum` accumulator.
    Sum(SumAccumulator),
    /// `min` accumulator.
    Min(MinAccumulator),
    /// `max` accumulator.
    Max(MaxAccumulator),
    /// `value_count` accumulator.
    ValueCount(ValueCountAccumulator),
    /// `stats` accumulator.
    Stats(StatsAccumulator),
    /// `extended_stats` accumulator.
    ExtendedStats(ExtendedStatsAccumulator),
    /// `weighted_avg` accumulator.
    WeightedAvg(WeightedAvgAccumulator),
    /// `cardinality` (HyperLogLog++) accumulator (boxed to keep scalar accumulators compact).
    Cardinality(Box<CardinalityAccumulator>),
    /// `percentiles` (T-Digest / HDR) accumulator (boxed to keep scalar accumulators compact).
    Percentiles(Box<PercentilesAccumulator>),
    /// `percentile_ranks` (T-Digest / HDR) accumulator (boxed to keep scalar accumulators compact).
    PercentileRanks(Box<PercentileRanksAccumulator>),
}

impl AnyMetricAccumulator {
    /// Constructs a fresh accumulator matching `spec`.
    #[must_use]
    pub fn from_spec(spec: &MetricAggSpec) -> Self {
        match spec {
            MetricAggSpec::Avg(s) => Self::Avg(AvgAccumulator::new(s.clone())),
            MetricAggSpec::Sum(s) => Self::Sum(SumAccumulator::new(s.clone())),
            MetricAggSpec::Min(s) => Self::Min(MinAccumulator::new(s.clone())),
            MetricAggSpec::Max(s) => Self::Max(MaxAccumulator::new(s.clone())),
            MetricAggSpec::ValueCount(s) => Self::ValueCount(ValueCountAccumulator::new(s.clone())),
            MetricAggSpec::Stats(s) => Self::Stats(StatsAccumulator::new(s.clone())),
            MetricAggSpec::ExtendedStats(s) => {
                Self::ExtendedStats(ExtendedStatsAccumulator::new(s.clone()))
            }
            MetricAggSpec::WeightedAvg(s) => {
                Self::WeightedAvg(WeightedAvgAccumulator::new(s.clone()))
            }
            MetricAggSpec::Cardinality(s) => {
                Self::Cardinality(Box::new(CardinalityAccumulator::new(s.clone())))
            }
            MetricAggSpec::Percentiles(s) => {
                Self::Percentiles(Box::new(PercentilesAccumulator::new(s.clone())))
            }
            MetricAggSpec::PercentileRanks(s) => {
                Self::PercentileRanks(Box::new(PercentileRanksAccumulator::new(s.clone())))
            }
            MetricAggSpec::TopHits(_)
            | MetricAggSpec::TopMetrics(_)
            | MetricAggSpec::GeoBounds(_)
            | MetricAggSpec::GeoCentroid(_)
            | MetricAggSpec::MatrixStats(_)
            | MetricAggSpec::MedianAbsoluteDeviation(_)
            | MetricAggSpec::VariableWidthHistogram(_) => {
                unreachable!(
                    "advanced metric aggregations (top_hits, top_metrics, geo_bounds, geo_centroid, matrix_stats, median_absolute_deviation, variable_width_histogram) are executed directly by executor::execute_aggs"
                )
            }
        }
    }

    /// Merges `other` into `self`.
    pub fn merge_same(&mut self, other: &Self) {
        match (self, other) {
            (Self::Avg(a), Self::Avg(b)) => a.merge(b),
            (Self::Sum(a), Self::Sum(b)) => a.merge(b),
            (Self::Min(a), Self::Min(b)) => a.merge(b),
            (Self::Max(a), Self::Max(b)) => a.merge(b),
            (Self::ValueCount(a), Self::ValueCount(b)) => a.merge(b),
            (Self::Stats(a), Self::Stats(b)) => a.merge(b),
            (Self::ExtendedStats(a), Self::ExtendedStats(b)) => a.merge(b),
            (Self::WeightedAvg(a), Self::WeightedAvg(b)) => a.merge(b),
            (Self::Cardinality(a), Self::Cardinality(b)) => a.merge(b),
            (Self::Percentiles(a), Self::Percentiles(b)) => a.merge(b),
            (Self::PercentileRanks(a), Self::PercentileRanks(b)) => a.merge(b),
            _ => {}
        }
    }

    /// Finalizes this accumulator into a [`MetricResult`].
    #[must_use]
    pub fn finalize(&self) -> MetricResult {
        match self {
            Self::Avg(a) => a.finalize(),
            Self::Sum(a) => a.finalize(),
            Self::Min(a) => a.finalize(),
            Self::Max(a) => a.finalize(),
            Self::ValueCount(a) => a.finalize(),
            Self::Stats(a) => a.finalize(),
            Self::ExtendedStats(a) => a.finalize(),
            Self::WeightedAvg(a) => a.finalize(),
            Self::Cardinality(a) => a.finalize(),
            Self::Percentiles(a) => a.finalize(),
            Self::PercentileRanks(a) => a.finalize(),
        }
    }

    /// The count and the numbers this accumulator is made of, sums with their compensation.
    /// `None` for the sketches, which keep their state themselves.
    pub(crate) fn numbers(&self) -> Option<(u64, Vec<f64>)> {
        Some(match self {
            Self::Avg(a) => (a.count, vec![a.sum, a.sum_delta]),
            Self::Sum(a) => (0, vec![a.sum, a.sum_delta]),
            Self::Min(a) => (a.count, vec![a.min]),
            Self::Max(a) => (a.count, vec![a.max]),
            Self::ValueCount(a) => (a.count, Vec::new()),
            Self::Stats(a) => (a.count, vec![a.sum, a.sum_delta, a.min, a.max]),
            Self::ExtendedStats(a) => (
                a.state.count,
                vec![
                    a.state.sum,
                    a.state.sum_delta,
                    a.state.sum_of_squares,
                    a.state.squares_delta,
                    a.state.min,
                    a.state.max,
                ],
            ),
            Self::WeightedAvg(a) => (
                0,
                vec![
                    a.weighted_sum,
                    a.weighted_delta,
                    a.weight_sum,
                    a.weight_delta,
                ],
            ),
            Self::Cardinality(_) | Self::Percentiles(_) | Self::PercentileRanks(_) => return None,
        })
    }

    /// Adds what [`Self::numbers`] gave for other documents. `None` when the numbers are not
    /// those of this kind of accumulator.
    pub(crate) fn add_numbers(&mut self, count: u64, numbers: &[f64]) -> Option<()> {
        let lower = |own: &mut f64, value: f64| {
            if value < *own {
                *own = value;
            }
        };
        let raise = |own: &mut f64, value: f64| {
            if value > *own {
                *own = value;
            }
        };
        match (self, numbers) {
            (Self::Avg(a), &[sum, delta]) => {
                add_compensated(&mut a.sum, &mut a.sum_delta, sum, delta);
                a.count = a.count.saturating_add(count);
            }
            (Self::Sum(a), &[sum, delta]) => {
                add_compensated(&mut a.sum, &mut a.sum_delta, sum, delta);
            }
            (Self::Min(a), &[min]) => {
                lower(&mut a.min, min);
                a.count = a.count.saturating_add(count);
            }
            (Self::Max(a), &[max]) => {
                raise(&mut a.max, max);
                a.count = a.count.saturating_add(count);
            }
            (Self::ValueCount(a), &[]) => a.count = a.count.saturating_add(count),
            (Self::Stats(a), &[sum, delta, min, max]) => {
                add_compensated(&mut a.sum, &mut a.sum_delta, sum, delta);
                lower(&mut a.min, min);
                raise(&mut a.max, max);
                a.count = a.count.saturating_add(count);
            }
            (Self::ExtendedStats(a), &[sum, delta, squares, squares_delta, min, max]) => {
                let s = &mut a.state;
                add_compensated(&mut s.sum, &mut s.sum_delta, sum, delta);
                add_compensated(
                    &mut s.sum_of_squares,
                    &mut s.squares_delta,
                    squares,
                    squares_delta,
                );
                lower(&mut s.min, min);
                raise(&mut s.max, max);
                s.count = s.count.saturating_add(count);
            }
            (Self::WeightedAvg(a), &[sum, delta, weight, weight_delta]) => {
                add_compensated(&mut a.weighted_sum, &mut a.weighted_delta, sum, delta);
                add_compensated(&mut a.weight_sum, &mut a.weight_delta, weight, weight_delta);
            }
            _ => return None,
        }
        Some(())
    }

    /// Estimated memory footprint in bytes for `BreakerKind::Request` accounting.
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        core::mem::size_of::<Self>() as u64
    }

    /// `true` once a column rendering was adopted; later batches of the column skip the lookup.
    fn render_settled(&self) -> bool {
        match self {
            Self::Avg(a) => a.is_date != Render::Plain,
            Self::Sum(a) => a.is_date != Render::Plain,
            Self::Min(a) => a.is_date != Render::Plain,
            Self::Max(a) => a.is_date != Render::Plain,
            Self::Stats(a) => a.is_date != Render::Plain,
            Self::ExtendedStats(a) => a.is_date != Render::Plain,
            _ => true,
        }
    }

    /// The field of a sum that no document has given a rendering yet. Its 0 is still rendered
    /// like the field; the other metrics have no value without documents.
    pub(crate) fn unrendered_zero_sum(&self) -> Option<&str> {
        match self {
            Self::Sum(a) if a.sum == 0.0 && a.is_date == Render::Plain => Some(&a.spec.field),
            _ => None,
        }
    }

    pub(crate) fn mark_render(&mut self, render: &Render) {
        match self {
            Self::Avg(a) => a.is_date.absorb(render),
            Self::Sum(a) => a.is_date.absorb(render),
            Self::Min(a) => a.is_date.absorb(render),
            Self::Max(a) => a.is_date.absorb(render),
            Self::Stats(a) => a.is_date.absorb(render),
            Self::ExtendedStats(a) => a.is_date.absorb(render),
            _ => {}
        }
    }

    pub(crate) fn push_batch(&mut self, values: &[f64]) {
        if values.is_empty() {
            return;
        }
        match self {
            Self::Avg(a) => {
                for &v in values {
                    kahan_add(&mut a.sum, &mut a.sum_delta, v);
                }
                a.count += values.len() as u64;
            }
            Self::Sum(a) => {
                for &v in values {
                    kahan_add(&mut a.sum, &mut a.sum_delta, v);
                }
            }
            Self::Min(a) => {
                if let Some((min_v, _)) = simd_min_max_f64(values) {
                    if a.count == 0 || min_v < a.min {
                        a.min = min_v;
                    }
                    a.count += values.len() as u64;
                }
            }
            Self::Max(a) => {
                if let Some((_, max_v)) = simd_min_max_f64(values) {
                    if a.count == 0 || max_v > a.max {
                        a.max = max_v;
                    }
                    a.count += values.len() as u64;
                }
            }
            Self::ValueCount(a) => {
                a.count += values.len() as u64;
            }
            Self::Stats(a) => {
                if let Some((min_v, max_v)) = simd_min_max_f64(values) {
                    if a.count == 0 {
                        a.min = min_v;
                        a.max = max_v;
                    } else {
                        if min_v < a.min {
                            a.min = min_v;
                        }
                        if max_v > a.max {
                            a.max = max_v;
                        }
                    }
                    for &v in values {
                        kahan_add(&mut a.sum, &mut a.sum_delta, v);
                    }
                    a.count += values.len() as u64;
                }
            }
            Self::ExtendedStats(a) => {
                a.state.push_slice(values);
            }
            Self::WeightedAvg(_)
            | Self::Cardinality(_)
            | Self::Percentiles(_)
            | Self::PercentileRanks(_) => {}
        }
    }

    pub(crate) fn push_missing(&mut self, missing_val: f64, missing_count: u64) {
        if missing_count == 0 {
            return;
        }
        match self {
            Self::Avg(a) => {
                for _ in 0..missing_count {
                    kahan_add(&mut a.sum, &mut a.sum_delta, missing_val);
                }
                a.count += missing_count;
            }
            Self::Sum(a) => {
                for _ in 0..missing_count {
                    kahan_add(&mut a.sum, &mut a.sum_delta, missing_val);
                }
            }
            Self::Min(a) => {
                if a.count == 0 || missing_val < a.min {
                    a.min = missing_val;
                }
                a.count += missing_count;
            }
            Self::Max(a) => {
                if a.count == 0 || missing_val > a.max {
                    a.max = missing_val;
                }
                a.count += missing_count;
            }
            Self::ValueCount(a) => {
                a.count += missing_count;
            }
            Self::Stats(a) => {
                if a.count == 0 {
                    a.min = missing_val;
                    a.max = missing_val;
                } else {
                    if missing_val < a.min {
                        a.min = missing_val;
                    }
                    if missing_val > a.max {
                        a.max = missing_val;
                    }
                }
                for _ in 0..missing_count {
                    kahan_add(&mut a.sum, &mut a.sum_delta, missing_val);
                }
                a.count += missing_count;
            }
            Self::ExtendedStats(a) => {
                a.state.push_repeated(missing_val, missing_count);
            }
            Self::WeightedAvg(_)
            | Self::Cardinality(_)
            | Self::Percentiles(_)
            | Self::PercentileRanks(_) => {}
        }
    }

    pub(crate) fn field_spec(&self) -> Option<&FieldMetricSpec> {
        match self {
            Self::Avg(a) => Some(&a.spec),
            Self::Sum(a) => Some(&a.spec),
            Self::Min(a) => Some(&a.spec),
            Self::Max(a) => Some(&a.spec),
            Self::ValueCount(a) => Some(&a.spec),
            Self::Stats(a) => Some(&a.spec),
            Self::ExtendedStats(a) => Some(&a.spec.field_spec),
            Self::WeightedAvg(_)
            | Self::Cardinality(_)
            | Self::Percentiles(_)
            | Self::PercentileRanks(_) => None,
        }
    }
}

/// Computes the effective active live-doc mask (`caller_mask & effective_live_docs`) for
/// `[base_doc, base_doc + 1024)` and returns `(eff_mask, active_count)`.
#[inline]
pub(crate) fn effective_mask_1024(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    caller_mask: &SelectionMask,
) -> ([u64; MICRO_BATCH_WORDS], u32) {
    let live = segment.effective_live_docs(sec);
    let mut eff = [0_u64; MICRO_BATCH_WORDS];
    if live.fill_selection_mask_1024(base_doc, &mut eff) == 0 {
        return ([0_u64; MICRO_BATCH_WORDS], 0);
    }
    let mut active = 0_u32;
    for (dst, &src) in eff.iter_mut().zip(caller_mask.as_words().iter()) {
        *dst &= src;
        active += dst.count_ones();
    }
    (eff, active)
}

#[inline]
fn count_ones_words(words: &[u64; MICRO_BATCH_WORDS]) -> u64 {
    words.iter().map(|w| u64::from(w.count_ones())).sum()
}

fn accumulate_unary_batch(
    acc: &mut AnyMetricAccumulator,
    base_doc: u32,
    caller_mask: &SelectionMask,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    let Some(spec) = acc.field_spec().cloned() else {
        return Ok(());
    };
    let (eff_mask, active_docs) = effective_mask_1024(segment, sec, base_doc, caller_mask);
    if active_docs == 0 {
        return Ok(());
    }

    // Fail-closed FLS: if field is denied or missing, treat all active docs as missing.
    let dv_opt = segment
        .field_id_by_name(&spec.field, sec)
        .and_then(|fid| segment.agg_doc_values(fid, sec));
    let Some(dv) = dv_opt else {
        if let Some(m) = spec.missing {
            acc.push_missing(m, u64::from(active_docs));
        }
        return Ok(());
    };

    if !dv.is_numeric() {
        if let AnyMetricAccumulator::ValueCount(vc) = acc
            && dv.column_kind() == ColumnKind::SortedKeyword
        {
            let mut present_mask = [0_u64; MICRO_BATCH_WORDS];
            let mut ord_count = 0_u64;
            let track_missing = spec.missing.is_some();
            dv.for_each_batch_1024_ordinals(base_doc, &eff_mask, |doc_id, _ord| {
                if track_missing {
                    let rel = (doc_id - base_doc) as usize;
                    present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                }
                ord_count += 1;
            })?;
            vc.count += ord_count;
            if track_missing {
                let mut missing_words = [0_u64; MICRO_BATCH_WORDS];
                for i in 0..MICRO_BATCH_WORDS {
                    missing_words[i] = eff_mask[i] & !present_mask[i];
                }
                vc.count += count_ones_words(&missing_words);
            }
            return Ok(());
        }
        let name = match acc {
            AnyMetricAccumulator::Avg(_) => "avg",
            AnyMetricAccumulator::Sum(_) => "sum",
            AnyMetricAccumulator::Min(_) => "min",
            AnyMetricAccumulator::Max(_) => "max",
            AnyMetricAccumulator::Stats(_) => "stats",
            AnyMetricAccumulator::ExtendedStats(_) => "extended_stats",
            _ => "",
        };
        let field_type = segment
            .field_id_by_name(&spec.field, sec)
            .and_then(|fid| segment.field_info(fid, sec))
            .map(|info| info.field_type.clone());
        let reason = match field_type {
            Some(field_type) if !name.is_empty() => format!(
                "Field [{}] of type [{field_type}] is not supported for aggregation [{name}]",
                spec.field
            ),
            _ => format!(
                "field [{}] has non-numeric Doc Values kind [{:?}]",
                spec.field,
                dv.column_kind()
            ),
        };
        return Err(QuorixError::IllegalArgument { reason });
    }

    if !acc.render_settled() {
        let render = Render::for_column(
            dv.column_kind(),
            (dv.column_kind() == ColumnKind::DateMillis)
                .then(|| {
                    segment
                        .field_id_by_name(&spec.field, sec)
                        .and_then(|fid| segment.date_format(fid, sec))
                })
                .flatten()
                .as_deref(),
        );
        acc.mark_render(&render);
    }

    if !dv.is_multi_valued() {
        accumulate_single_valued_unary(acc, &dv, base_doc, &eff_mask, active_docs, spec.missing)?;
    } else {
        accumulate_multi_valued_unary(acc, &dv, base_doc, &eff_mask, spec.missing)?;
    }
    Ok(())
}

fn accumulate_single_valued_unary(
    acc: &mut AnyMetricAccumulator,
    dv: &ScopedDocValues<'_>,
    base_doc: u32,
    eff_mask: &[u64; MICRO_BATCH_WORDS],
    active_docs: u32,
    missing: Option<f64>,
) -> QuorixResult<()> {
    let mut presence = [0_u64; MICRO_BATCH_WORDS];
    let mut packed = [0.0_f64; MICRO_BATCH_DOCS];
    let mut count = 0_usize;

    let present_docs = match dv.column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            let mut raw = [0_i64; MICRO_BATCH_DOCS];
            let p = dv.extract_batch_1024_i64(base_doc, eff_mask, &mut presence, &mut raw)?;
            for (word_idx, &w_bits) in presence.iter().enumerate() {
                let mut w = w_bits;
                let base = word_idx << 6;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    packed[count] = raw[base + bit] as f64;
                    count += 1;
                    w &= w - 1;
                }
            }
            p
        }
        ColumnKind::NumericU64 => {
            let mut raw = [0_u64; MICRO_BATCH_DOCS];
            let p = dv.extract_batch_1024_u64(base_doc, eff_mask, &mut presence, &mut raw)?;
            for (word_idx, &w_bits) in presence.iter().enumerate() {
                let mut w = w_bits;
                let base = word_idx << 6;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    packed[count] = raw[base + bit] as f64;
                    count += 1;
                    w &= w - 1;
                }
            }
            p
        }
        ColumnKind::NumericF64 => {
            let mut raw = [0.0_f64; MICRO_BATCH_DOCS];
            let p = dv.extract_batch_1024_f64(base_doc, eff_mask, &mut presence, &mut raw)?;
            for (word_idx, &w_bits) in presence.iter().enumerate() {
                let mut w = w_bits;
                let base = word_idx << 6;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    packed[count] = raw[base + bit];
                    count += 1;
                    w &= w - 1;
                }
            }
            p
        }
        ColumnKind::Boolean => {
            let mut raw = [false; MICRO_BATCH_DOCS];
            let p = dv.extract_batch_1024_bool(base_doc, eff_mask, &mut presence, &mut raw)?;
            for (word_idx, &w_bits) in presence.iter().enumerate() {
                let mut w = w_bits;
                let base = word_idx << 6;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    packed[count] = if raw[base + bit] { 1.0 } else { 0.0 };
                    count += 1;
                    w &= w - 1;
                }
            }
            p
        }
        ColumnKind::SortedKeyword => return Ok(()),
    };

    if count > 0 {
        acc.push_batch(&packed[..count]);
    }
    if let Some(m) = missing {
        let missing_docs = u64::from(active_docs.saturating_sub(present_docs));
        acc.push_missing(m, missing_docs);
    }
    Ok(())
}

fn accumulate_multi_valued_unary(
    acc: &mut AnyMetricAccumulator,
    dv: &ScopedDocValues<'_>,
    base_doc: u32,
    eff_mask: &[u64; MICRO_BATCH_WORDS],
    missing: Option<f64>,
) -> QuorixResult<()> {
    let mut seen = [0_u64; MICRO_BATCH_WORDS];
    let mut buf = Vec::with_capacity(MICRO_BATCH_DOCS);

    let flush = |acc: &mut AnyMetricAccumulator, buf: &mut Vec<f64>| {
        if buf.len() >= MICRO_BATCH_DOCS {
            acc.push_batch(buf);
            buf.clear();
        }
    };

    match dv.column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            dv.for_each_batch_1024_i64(base_doc, eff_mask, |doc_id, vals| {
                let rel = (doc_id - base_doc) as usize;
                seen[rel >> 6] |= 1_u64 << (rel & 63);
                for &v in vals {
                    buf.push(v as f64);
                    flush(acc, &mut buf);
                }
            })?;
        }
        ColumnKind::NumericU64 => {
            dv.for_each_batch_1024_u64(base_doc, eff_mask, |doc_id, vals| {
                let rel = (doc_id - base_doc) as usize;
                seen[rel >> 6] |= 1_u64 << (rel & 63);
                for &v in vals {
                    buf.push(v as f64);
                    flush(acc, &mut buf);
                }
            })?;
        }
        ColumnKind::NumericF64 => {
            dv.for_each_batch_1024_f64(base_doc, eff_mask, |doc_id, vals| {
                let rel = (doc_id - base_doc) as usize;
                seen[rel >> 6] |= 1_u64 << (rel & 63);
                for &v in vals {
                    buf.push(v);
                    flush(acc, &mut buf);
                }
            })?;
        }
        ColumnKind::Boolean => {
            dv.for_each_batch_1024_bool(base_doc, eff_mask, |doc_id, vals| {
                let rel = (doc_id - base_doc) as usize;
                seen[rel >> 6] |= 1_u64 << (rel & 63);
                for &v in vals {
                    buf.push(if v { 1.0 } else { 0.0 });
                    flush(acc, &mut buf);
                }
            })?;
        }
        ColumnKind::SortedKeyword => return Ok(()),
    }

    if !buf.is_empty() {
        acc.push_batch(&buf);
    }

    if let Some(m) = missing {
        let mut missing_words = [0_u64; MICRO_BATCH_WORDS];
        for i in 0..MICRO_BATCH_WORDS {
            missing_words[i] = eff_mask[i] & !seen[i];
        }
        let missing_docs = count_ones_words(&missing_words);
        acc.push_missing(m, missing_docs);
    }
    Ok(())
}

pub(crate) fn load_single_valued_f64_batch(
    dv: &ScopedDocValues<'_>,
    base_doc: u32,
    eff_mask: &[u64; MICRO_BATCH_WORDS],
    out_presence: &mut [u64; MICRO_BATCH_WORDS],
    out_values: &mut [f64; MICRO_BATCH_DOCS],
) -> QuorixResult<()> {
    match dv.column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            let mut raw = [0_i64; MICRO_BATCH_DOCS];
            let _ = dv.extract_batch_1024_i64(base_doc, eff_mask, out_presence, &mut raw)?;
            for (word_idx, &w_bits) in out_presence.iter().enumerate() {
                let mut w = w_bits;
                let base = word_idx << 6;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    out_values[base + bit] = raw[base + bit] as f64;
                    w &= w - 1;
                }
            }
        }
        ColumnKind::NumericU64 => {
            let mut raw = [0_u64; MICRO_BATCH_DOCS];
            let _ = dv.extract_batch_1024_u64(base_doc, eff_mask, out_presence, &mut raw)?;
            for (word_idx, &w_bits) in out_presence.iter().enumerate() {
                let mut w = w_bits;
                let base = word_idx << 6;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    out_values[base + bit] = raw[base + bit] as f64;
                    w &= w - 1;
                }
            }
        }
        ColumnKind::NumericF64 => {
            let _ = dv.extract_batch_1024_f64(base_doc, eff_mask, out_presence, out_values)?;
        }
        ColumnKind::Boolean => {
            let mut raw = [false; MICRO_BATCH_DOCS];
            let _ = dv.extract_batch_1024_bool(base_doc, eff_mask, out_presence, &mut raw)?;
            for (word_idx, &w_bits) in out_presence.iter().enumerate() {
                let mut w = w_bits;
                let base = word_idx << 6;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    out_values[base + bit] = if raw[base + bit] { 1.0 } else { 0.0 };
                    w &= w - 1;
                }
            }
        }
        ColumnKind::SortedKeyword => {}
    }
    Ok(())
}

fn accumulate_weighted_avg_batch(
    acc: &mut WeightedAvgAccumulator,
    base_doc: u32,
    caller_mask: &SelectionMask,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    let (eff_mask, active_docs) = effective_mask_1024(segment, sec, base_doc, caller_mask);
    if active_docs == 0 {
        return Ok(());
    }

    let val_dv = segment
        .field_id_by_name(&acc.spec.value.field, sec)
        .and_then(|fid| segment.agg_doc_values(fid, sec));
    let wt_dv = segment
        .field_id_by_name(&acc.spec.weight.field, sec)
        .and_then(|fid| segment.agg_doc_values(fid, sec));

    if let Some(ref dv) = val_dv
        && !dv.is_numeric()
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "weighted_avg value field [{}] is non-numeric [{:?}]",
                acc.spec.value.field,
                dv.column_kind()
            ),
        });
    }
    if let Some(ref dv) = wt_dv {
        if !dv.is_numeric() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "weighted_avg weight field [{}] is non-numeric [{:?}]",
                    acc.spec.weight.field,
                    dv.column_kind()
                ),
            });
        }
        if dv.is_multi_valued() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "weighted_avg weight field [{}] cannot be multi-valued",
                    acc.spec.weight.field
                ),
            });
        }
    }

    // Both missing / FLS-denied: apply missing defaults only if both sides define `missing`.
    if val_dv.is_none() && wt_dv.is_none() {
        if let (Some(mv), Some(mw)) = (acc.spec.value.missing, acc.spec.weight.missing) {
            let n = f64::from(active_docs);
            acc.weighted_sum += mv * mw * n;
            acc.weight_sum += mw * n;
        }
        return Ok(());
    }

    let mut wt_presence = [0_u64; MICRO_BATCH_WORDS];
    let mut wt_values = [0.0_f64; MICRO_BATCH_DOCS];
    if let Some(ref dv) = wt_dv {
        load_single_valued_f64_batch(dv, base_doc, &eff_mask, &mut wt_presence, &mut wt_values)?;
    }

    let val_missing = acc.spec.value.missing;
    let wt_missing = acc.spec.weight.missing;

    let mut packed_v = Vec::with_capacity(MICRO_BATCH_DOCS);
    let mut packed_w = Vec::with_capacity(MICRO_BATCH_DOCS);

    let is_multi_val = val_dv
        .as_ref()
        .is_some_and(ScopedDocValues::is_multi_valued);

    if !is_multi_val {
        let mut val_presence = [0_u64; MICRO_BATCH_WORDS];
        let mut val_values = [0.0_f64; MICRO_BATCH_DOCS];
        if let Some(ref dv) = val_dv {
            load_single_valued_f64_batch(
                dv,
                base_doc,
                &eff_mask,
                &mut val_presence,
                &mut val_values,
            )?;
        }

        for (word_idx, &eff_word) in eff_mask.iter().enumerate() {
            let mut w = eff_word;
            let base = word_idx << 6;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                let bit_mask = 1_u64 << bit;
                let rel = base + bit;
                let v = if (val_presence[word_idx] & bit_mask) != 0 {
                    Some(val_values[rel])
                } else {
                    val_missing
                };
                let wt = if (wt_presence[word_idx] & bit_mask) != 0 {
                    Some(wt_values[rel])
                } else {
                    wt_missing
                };
                if let (Some(vv), Some(ww)) = (v, wt) {
                    packed_v.push(vv);
                    packed_w.push(ww);
                }
                w &= w - 1;
            }
        }
    } else if let Some(ref dv) = val_dv {
        let mut seen = [0_u64; MICRO_BATCH_WORDS];
        let mut push_pair = |doc_id: u32, v: f64| {
            let rel = (doc_id - base_doc) as usize;
            let word_idx = rel >> 6;
            let bit_mask = 1_u64 << (rel & 63);
            seen[word_idx] |= bit_mask;
            let wt = if (wt_presence[word_idx] & bit_mask) != 0 {
                Some(wt_values[rel])
            } else {
                wt_missing
            };
            if let Some(ww) = wt {
                packed_v.push(v);
                packed_w.push(ww);
            }
        };

        match dv.column_kind() {
            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                dv.for_each_batch_1024_i64(base_doc, &eff_mask, |doc_id, vals| {
                    for &v in vals {
                        push_pair(doc_id, v as f64);
                    }
                })?;
            }
            ColumnKind::NumericU64 => {
                dv.for_each_batch_1024_u64(base_doc, &eff_mask, |doc_id, vals| {
                    for &v in vals {
                        push_pair(doc_id, v as f64);
                    }
                })?;
            }
            ColumnKind::NumericF64 => {
                dv.for_each_batch_1024_f64(base_doc, &eff_mask, |doc_id, vals| {
                    for &v in vals {
                        push_pair(doc_id, v);
                    }
                })?;
            }
            ColumnKind::Boolean => {
                dv.for_each_batch_1024_bool(base_doc, &eff_mask, |doc_id, vals| {
                    for &v in vals {
                        push_pair(doc_id, if v { 1.0 } else { 0.0 });
                    }
                })?;
            }
            ColumnKind::SortedKeyword => {}
        }

        if let Some(mv) = val_missing {
            for (word_idx, &eff_word) in eff_mask.iter().enumerate() {
                let mut w = eff_word & !seen[word_idx];
                let base = word_idx << 6;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    let bit_mask = 1_u64 << bit;
                    let rel = base + bit;
                    let wt = if (wt_presence[word_idx] & bit_mask) != 0 {
                        Some(wt_values[rel])
                    } else {
                        wt_missing
                    };
                    if let Some(ww) = wt {
                        packed_v.push(mv);
                        packed_w.push(ww);
                    }
                    w &= w - 1;
                }
            }
        }
    }

    if !packed_v.is_empty() {
        for (v, w) in packed_v.iter().zip(&packed_w) {
            kahan_add(&mut acc.weighted_sum, &mut acc.weighted_delta, v * w);
            kahan_add(&mut acc.weight_sum, &mut acc.weight_delta, *w);
        }
    }
    Ok(())
}

impl SegmentAggregator for AnyMetricAccumulator {
    fn accumulate_batch(
        &mut self,
        base_doc: u32,
        mask: &SelectionMask,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        match self {
            Self::WeightedAvg(acc) => {
                accumulate_weighted_avg_batch(acc, base_doc, mask, segment, sec)
            }
            other => accumulate_unary_batch(other, base_doc, mask, segment, sec),
        }
    }

    fn merge_from(&mut self, other: &dyn SegmentAggregator) {
        let _ = other;
    }

    fn estimated_bytes(&self) -> u64 {
        AnyMetricAccumulator::estimated_bytes(self)
    }

    fn finalize_metric(&self) -> MetricResult {
        AnyMetricAccumulator::finalize(self)
    }
}

#[cfg(test)]
mod overflow_variance_tests {
    use super::WelfordState;

    #[test]
    fn variance_uses_compensated_raw_moments() {
        let mut st = WelfordState::new();
        for v in [1.0, 51.0, 101.0, 151.0] {
            st.push(v);
        }
        assert_eq!(st.variance_population(), Some(3125.0));
        let sd = st.variance_population().map(f64::sqrt).unwrap();
        assert_eq!(st.mean() - 3.0 * sd, -91.70509831248421);
        let mut other = WelfordState::new();
        other.push_slice(&[1.0, 51.0]);
        let mut rest = WelfordState::new();
        rest.push_slice(&[101.0, 151.0]);
        other.merge(&rest);
        assert_eq!(other.sum, 304.0);
        assert_eq!(other.sum_of_squares, 35604.0);
    }

    #[test]
    fn one_value_has_no_sample_variance() {
        let mut st = WelfordState::new();
        assert!(st.variance_sampling().is_none());
        st.push(4.0);
        assert!(st.variance_sampling().unwrap().is_nan());
        assert_eq!(st.variance_population(), Some(0.0));
    }

    #[test]
    fn overflowed_sum_of_squares_yields_nan_variance() {
        let mut st = WelfordState::new();
        for v in [0.0, 0.0, 1.5, 1e300, 2.5] {
            st.push(v);
        }
        assert!(st.variance_population().unwrap().is_nan());
        assert!(st.variance_sampling().unwrap().is_nan());
    }
}
