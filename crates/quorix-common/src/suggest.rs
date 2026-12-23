//! The ` did you mean ...?` hint OpenSearch adds to an unknown name.

/// `1 - edit distance / longest length`, the similarity of two names.
fn similarity(a: &str, b: &str) -> f32 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() || b.is_empty() {
        return if a.len() == b.len() { 1.0 } else { 0.0 };
    }
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut current = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let substitution = previous[j] + usize::from(ca != cb);
            current.push(substitution.min(previous[j + 1] + 1).min(current[j] + 1));
        }
        previous = current;
    }
    1.0 - previous[b.len()] as f32 / a.len().max(b.len()) as f32
}

/// The suffix for an unknown name: ` did you mean [x]?` or ` did you mean any of [x, y]?`, empty
/// when no candidate is close enough.
#[must_use]
pub fn did_you_mean(unknown: &str, candidates: &[&str]) -> String {
    // Names far longer than any candidate are not worth comparing.
    if unknown.len() > 256 {
        return String::new();
    }
    let mut scored: Vec<(f32, &str)> = Vec::new();
    for candidate in candidates {
        let score = similarity(unknown, candidate);
        if score > 0.5 && !scored.iter().any(|(_, seen)| seen == candidate) {
            scored.push((score, candidate));
        }
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    match scored.as_slice() {
        [] => String::new(),
        [(_, only)] => format!(" did you mean [{only}]?"),
        many => {
            let names: Vec<&str> = many.iter().map(|(_, name)| *name).collect();
            format!(" did you mean any of [{}]?", names.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::did_you_mean;

    #[test]
    fn names_the_close_candidates_only() {
        assert_eq!(
            did_you_mean("boool", &["bool", "term", "match"]),
            " did you mean [bool]?"
        );
        assert_eq!(did_you_mean("zzzzzz", &["bool", "term"]), "");
    }
}
