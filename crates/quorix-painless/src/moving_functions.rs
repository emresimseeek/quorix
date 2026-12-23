//! `MovingFunctions` of the `moving-function` script context: smoothing models over a window of
//! `double` values. Gaps are `NaN` values that every function skips.

#![deny(unsafe_code)]

/// Largest `numForecasts` a script may ask for.
pub const MAX_FORECASTS: usize = 10_000;

/// `MovingFunctions.max`.
#[must_use]
pub fn max(values: &[f64]) -> f64 {
    values.iter().copied().reduce(java_max).unwrap_or(f64::NAN)
}

/// `Math.max`: a gap poisons the result and `0.0` is above `-0.0`.
fn java_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() { b } else { a }
    } else if a >= b {
        a
    } else {
        b
    }
}

/// `Math.min`.
fn java_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() { a } else { b }
    } else if a <= b {
        a
    } else {
        b
    }
}

/// `MovingFunctions.min`.
#[must_use]
pub fn min(values: &[f64]) -> f64 {
    values.iter().copied().reduce(java_min).unwrap_or(f64::NAN)
}

/// `MovingFunctions.sum`; gaps count as zero.
#[must_use]
pub fn sum(values: &[f64]) -> f64 {
    // Compensated summation as in `DoubleStream.sum`.
    let (mut sum, mut comp, mut simple) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &v in values {
        let v = if v.is_nan() { 0.0 } else { v };
        simple += v;
        let tmp = v - comp;
        let next = sum + tmp;
        comp = (next - sum) - tmp;
        sum = next;
    }
    let total = sum - comp;
    if total.is_nan() && simple.is_infinite() {
        simple
    } else {
        total
    }
}

/// `MovingFunctions.unweightedAvg`.
#[must_use]
pub fn unweighted_avg(values: &[f64]) -> f64 {
    let mut total = 0.0;
    let mut count = 0_u64;
    for &v in values.iter().filter(|v| !v.is_nan()) {
        total += v;
        count += 1;
    }
    if count == 0 {
        f64::NAN
    } else {
        total / count as f64
    }
}

/// `MovingFunctions.stdDev` around `avg`.
#[must_use]
pub fn std_dev(values: &[f64], avg: f64) -> f64 {
    if avg.is_nan() {
        return f64::NAN;
    }
    let mut squared = 0.0;
    let mut count = 0_u64;
    for &v in values.iter().filter(|v| !v.is_nan()) {
        squared += (v - avg).powi(2);
        count += 1;
    }
    (squared / count as f64).sqrt()
}

/// `MovingFunctions.linearWeightedAvg`; the total weight starts at one as in OpenSearch.
#[must_use]
pub fn linear_weighted_avg(values: &[f64]) -> f64 {
    let mut avg = 0.0;
    let mut total_weight = 1_u64;
    for (current, &v) in (1_u64..).zip(values.iter().filter(|v| !v.is_nan())) {
        avg += v * current as f64;
        total_weight += current;
    }
    if total_weight == 1 {
        f64::NAN
    } else {
        avg / total_weight as f64
    }
}

/// `MovingFunctions.ewma`.
#[must_use]
pub fn ewma(values: &[f64], alpha: f64) -> f64 {
    let mut avg = f64::NAN;
    let mut first = true;
    for &v in values.iter().filter(|v| !v.is_nan()) {
        if first {
            avg = v;
            first = false;
        } else {
            avg = v * alpha + avg * (1.0 - alpha);
        }
    }
    avg
}

/// `MovingFunctions.holtForecast`.
#[must_use]
pub fn holt_forecast(values: &[f64], alpha: f64, beta: f64, num_forecasts: usize) -> Vec<f64> {
    let (mut s, mut b) = (0.0, 0.0);
    let (mut last_s, mut last_b) = (0.0, 0.0);
    let mut counter = 0_u64;
    for &v in values.iter().filter(|v| !v.is_nan()) {
        if counter == 0 {
            s = v;
            b = 0.0;
        } else {
            s = alpha * v + (1.0 - alpha) * (last_s + last_b);
            b = beta * (s - last_s) + (1.0 - beta) * last_b;
        }
        counter += 1;
        last_s = s;
        last_b = b;
    }
    if counter == 0 {
        return vec![f64::NAN; num_forecasts];
    }
    (0..num_forecasts).map(|i| s + i as f64 * b).collect()
}

/// `MovingFunctions.holt`.
#[must_use]
pub fn holt(values: &[f64], alpha: f64, beta: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    holt_forecast(values, alpha, beta, 1)[0]
}

/// Error of a Holt-Winters model without two full seasons of data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotEnoughData(pub String);

/// `MovingFunctions.holtWintersForecast`.
#[allow(clippy::too_many_arguments)]
pub fn holt_winters_forecast(
    values: &[f64],
    alpha: f64,
    beta: f64,
    gamma: f64,
    period: usize,
    padding: f64,
    multiplicative: bool,
    num_forecasts: usize,
) -> Result<Vec<f64>, NotEnoughData> {
    if period == 0 || period.checked_mul(2).is_none_or(|n| values.len() < n) {
        return Err(NotEnoughData(format!(
            "Holt-Winters aggregation requires at least (2 * period == 2 * {period} == {}) \
             data-points to function.  Only [{}] were provided.",
            period.saturating_mul(2),
            values.len()
        )));
    }
    let mut vs = vec![0.0; values.len()];
    let mut counter = 0;
    for &v in values.iter().filter(|v| !v.is_nan()) {
        vs[counter] = v + padding;
        counter += 1;
    }
    if counter == 0 {
        return Ok(vec![f64::NAN; num_forecasts]);
    }
    let (mut s, mut b) = (0.0, 0.0);
    for i in 0..period {
        s += vs[i];
        b += (vs[i + period] - vs[i]) / period as f64;
    }
    s /= period as f64;
    b /= period as f64;
    let mut last_s = s;
    let mut last_b = 0.0;
    let mut seasonal = vec![0.0; values.len()];
    if s != 0.0 {
        for i in 0..period {
            seasonal[i] = vs[i] / s;
        }
    }
    for i in period..vs.len() {
        s = if multiplicative {
            alpha * (vs[i] / seasonal[i - period]) + (1.0 - alpha) * (last_s + last_b)
        } else {
            alpha * (vs[i] - seasonal[i - period]) + (1.0 - alpha) * (last_s + last_b)
        };
        b = beta * (s - last_s) + (1.0 - beta) * last_b;
        seasonal[i] = if multiplicative {
            gamma * (vs[i] / (last_s + last_b)) + (1.0 - gamma) * seasonal[i - period]
        } else {
            gamma * (vs[i] - (last_s - last_b)) + (1.0 - gamma) * seasonal[i - period]
        };
        last_s = s;
        last_b = b;
    }
    Ok((1..=num_forecasts)
        .map(|i| {
            let idx = values.len() - period + ((i - 1) % period);
            if multiplicative {
                (s + i as f64 * b) * seasonal[idx]
            } else {
                s + i as f64 * b + seasonal[idx]
            }
        })
        .collect())
}

/// `MovingFunctions.holtWinters`.
pub fn holt_winters(
    values: &[f64],
    alpha: f64,
    beta: f64,
    gamma: f64,
    period: usize,
    multiplicative: bool,
) -> Result<f64, NotEnoughData> {
    if values.is_empty() {
        return Ok(f64::NAN);
    }
    let padding = if multiplicative { 0.000_000_000_1 } else { 0.0 };
    Ok(holt_winters_forecast(
        values,
        alpha,
        beta,
        gamma,
        period,
        padding,
        multiplicative,
        1,
    )?[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_weighted_avg_starts_its_total_weight_at_one() {
        // (1 * 1 + 2 * 2) / (1 + 1 + 2)
        assert!((linear_weighted_avg(&[1.0, 2.0]) - 1.25).abs() < 1e-12);
    }

    #[test]
    fn holt_forecasts_the_smoothed_level() {
        // First value seeds the level, trend stays zero until the second value.
        assert_eq!(holt(&[4.0], 0.5, 0.5), 4.0);
        let v = holt(&[1.0, 3.0], 0.5, 0.5);
        // s = 0.5 * 3 + 0.5 * (1 + 0) = 2
        assert!((v - 2.0).abs() < 1e-12);
    }

    #[test]
    fn gaps_are_skipped() {
        assert_eq!(sum(&[1.0, f64::NAN, 2.0]), 3.0);
        assert_eq!(ewma(&[f64::NAN, 2.0, 4.0], 0.5), 3.0);
        assert!(unweighted_avg(&[f64::NAN]).is_nan());
    }

    #[test]
    fn min_and_max_follow_math_min_and_max() {
        assert!(max(&[1.0, f64::NAN, 3.0]).is_nan());
        assert!(min(&[1.0, f64::NAN]).is_nan());
        assert!(max(&[-0.0, 0.0]).is_sign_positive());
        assert!(min(&[0.0, -0.0]).is_sign_negative());
        assert_eq!(max(&[1.0, 5.0, 3.0]), 5.0);
    }

    #[test]
    fn sum_is_compensated() {
        assert_eq!(sum(&[0.1; 10]), 1.0);
    }

    #[test]
    fn holt_winters_needs_two_seasons() {
        assert!(holt_winters(&[1.0, 2.0, 3.0], 0.1, 0.1, 0.1, 2, false).is_err());
        let v = holt_winters(&[1.0, 2.0, 1.0, 2.0, 1.0, 2.0], 0.3, 0.1, 0.1, 2, false)
            .expect("two seasons are enough");
        assert!(v.is_finite());
    }
}
