//! Exact reading of decimal literals, the way Java's `BigDecimal` reads them.

/// A decimal literal cut toward zero: the whole part and whether a non-zero fraction was dropped.
///
/// The literal is an optional sign, digits with an optional fraction and an optional exponent.
/// `None` for anything else and for a whole part beyond 38 digits.
#[must_use]
pub fn truncated_decimal(raw: &str) -> Option<(i128, bool)> {
    let (negative, rest) = match raw.as_bytes().first()? {
        b'-' => (true, &raw[1..]),
        b'+' => (false, &raw[1..]),
        _ => (false, raw),
    };
    let (mantissa, exponent) = match rest.find(['e', 'E']) {
        Some(at) => (&rest[..at], rest[at + 1..].parse::<i64>().ok()?),
        None => (rest, 0),
    };
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if int_part.len() + frac_part.len() == 0
        || !int_part
            .bytes()
            .chain(frac_part.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let digits: Vec<u8> = int_part.bytes().chain(frac_part.bytes()).collect();
    // The value is `digits * 10^-scale`.
    let scale = i64::try_from(frac_part.len()).ok()?.checked_sub(exponent)?;
    let Some(first) = digits.iter().position(|&d| d != b'0') else {
        return Some((0, false));
    };
    let significant = &digits[first..];
    let (kept, dropped) = if scale > 0 {
        let cut = usize::try_from(scale).unwrap_or(usize::MAX);
        let kept_len = significant.len().saturating_sub(cut);
        let (kept, cut_off) = significant.split_at(kept_len);
        (kept, cut_off.iter().any(|&d| d != b'0'))
    } else {
        (significant, false)
    };
    let zeros = scale.min(0).unsigned_abs();
    if kept.is_empty() {
        return Some((0, dropped));
    }
    if (kept.len() as u64).saturating_add(zeros) > 38 {
        return None;
    }
    let mut value: i128 = 0;
    for &d in kept {
        value = value * 10 + i128::from(d - b'0');
    }
    for _ in 0..zeros {
        value *= 10;
    }
    Some((if negative { -value } else { value }, dropped))
}

#[cfg(test)]
mod tests {
    use super::truncated_decimal;

    #[test]
    fn cuts_toward_zero_without_losing_digits() {
        assert_eq!(
            truncated_decimal("10223372036854775807.23"),
            Some((10_223_372_036_854_775_807, true))
        );
        assert_eq!(truncated_decimal("-0.5"), Some((0, true)));
        assert_eq!(truncated_decimal("-7.9"), Some((-7, true)));
        assert_eq!(truncated_decimal("+5"), Some((5, false)));
        assert_eq!(truncated_decimal("1e3"), Some((1000, false)));
        assert_eq!(truncated_decimal("12.50E1"), Some((125, false)));
        assert_eq!(truncated_decimal("1.0"), Some((1, false)));
        assert_eq!(truncated_decimal("0e99999"), Some((0, false)));
    }

    #[test]
    fn refuses_what_is_not_a_decimal() {
        for bad in [
            "", "-", " 7", "7 ", "1.2.3", "e5", "1e", "0x10", ".", "1e99999",
        ] {
            assert_eq!(truncated_decimal(bad), None, "{bad}");
        }
    }
}
