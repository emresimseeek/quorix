//! `rest_total_hits_as_int`: rewrites `"total":{"value":N,"relation":"eq"}` to `"total":N`.

const HITS: &[u8] = b"\"hits\":{";
const OPEN: &[u8] = b"\"total\":{";
const OPEN_SORTED: &[u8] = b"\"total\":{\"relation\":\"";
const MIDDLE: &[u8] = b",\"relation\":\"";

/// Whether the request path belongs to a search endpoint that renders `hits.total`.
pub(crate) fn path_renders_hits(path: &str) -> bool {
    path.contains("/_search") || path.contains("/_msearch")
}

/// Replaces every total-hits object in a compact JSON body with its plain count. A `hits`
/// object that has no total (`track_total_hits: false`) gets `-1`.
pub(crate) fn rewrite_total_hits(body: &[u8]) -> Option<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(body.len());
    let mut pos = 0;
    let mut changed = false;
    while let Some(at) = find(&body[pos..], b"\"") {
        let quote = pos + at;
        let rest = &body[quote..];
        // Aggregation results are built with sorted keys, search hits with `total` first.
        let total = if rest.starts_with(OPEN_SORTED) {
            parse_total(&rest[OPEN.len()..]).map(|(count, used)| (count, OPEN.len() + used))
        } else if rest.starts_with(HITS) && rest[HITS.len()..].starts_with(OPEN) {
            let from = HITS.len() + OPEN.len();
            parse_total(&rest[from..]).map(|(count, used)| (count, from + used))
        } else {
            None
        };
        if let Some((count, used)) = total {
            let keep = if rest.starts_with(HITS) {
                HITS.len()
            } else {
                0
            };
            out.extend_from_slice(&body[pos..quote + keep]);
            out.extend_from_slice(b"\"total\":");
            out.extend_from_slice(count);
            pos = quote + used;
            changed = true;
        } else if rest.starts_with(HITS) && rest[HITS.len()..].starts_with(b"\"max_score\"") {
            out.extend_from_slice(&body[pos..quote + HITS.len()]);
            out.extend_from_slice(b"\"total\":-1,");
            pos = quote + HITS.len();
            changed = true;
        } else {
            out.extend_from_slice(&body[pos..=quote]);
            pos = quote + 1;
        }
    }
    if !changed {
        return None;
    }
    out.extend_from_slice(&body[pos..]);
    Some(out)
}

/// The count and the length of `value":N,"relation":"x"}` or `relation":"x","value":N}`
/// (after the opening brace).
fn parse_total(body: &[u8]) -> Option<(&[u8], usize)> {
    let digits = |from: usize| {
        body[from..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count()
    };
    let relation = |from: usize| -> Option<usize> {
        let close = find(&body[from..], b"\"")?;
        Some(from + close + 1)
    };
    if body.starts_with(b"\"value\":") {
        let from = b"\"value\":".len();
        let n = digits(from);
        let after = from + n;
        if n == 0 || !body[after..].starts_with(MIDDLE) {
            return None;
        }
        let end = relation(after + MIDDLE.len())?;
        body[end..]
            .starts_with(b"}")
            .then_some((&body[from..after], end + 1))
    } else if body.starts_with(b"\"relation\":\"") {
        let end = relation(b"\"relation\":\"".len())?;
        let value = b",\"value\":";
        if !body[end..].starts_with(value) {
            return None;
        }
        let from = end + value.len();
        let n = digits(from);
        (n > 0 && body[from + n..].starts_with(b"}"))
            .then_some((&body[from..from + n], from + n + 1))
    } else {
        None
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_every_total() {
        let body = br#"{"hits":{"total":{"value":12,"relation":"gte"},"hits":[]},"x":{"hits":{"total":{"value":3,"relation":"eq"}}}}"#;
        let out = rewrite_total_hits(body).unwrap();
        assert_eq!(
            out,
            br#"{"hits":{"total":12,"hits":[]},"x":{"hits":{"total":3}}}"#.to_vec()
        );
        assert!(rewrite_total_hits(br#"{"total":{"value":1}}"#).is_none());
        let out =
            rewrite_total_hits(br#"{"hits":{"total":{"relation":"eq","value":4},"hits":[]}}"#)
                .unwrap();
        assert_eq!(out, br#"{"hits":{"total":4,"hits":[]}}"#.to_vec());
        let out = rewrite_total_hits(br#"{"hits":{"max_score":null,"hits":[]}}"#).unwrap();
        assert_eq!(
            out,
            br#"{"hits":{"total":-1,"max_score":null,"hits":[]}}"#.to_vec()
        );
    }
}
