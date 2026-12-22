//! `rest_total_hits_as_int`: rewrites `"total":{"value":N,"relation":"eq"}` to `"total":N`.

const OPEN: &[u8] = b"\"total\":{\"value\":";
const MIDDLE: &[u8] = b",\"relation\":\"";

/// Whether the request path belongs to a search endpoint that renders `hits.total`.
pub(crate) fn path_renders_hits(path: &str) -> bool {
    path.contains("/_search") || path.contains("/_msearch")
}

/// Replaces every total-hits object in a compact JSON body with its plain count.
pub(crate) fn rewrite_total_hits(body: &[u8]) -> Option<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(body.len());
    let mut pos = 0;
    let mut changed = false;
    while let Some(at) = find(&body[pos..], OPEN) {
        let start = pos + at;
        let digits_from = start + OPEN.len();
        let digits = body[digits_from..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
        let after = digits_from + digits;
        let close = after + MIDDLE.len();
        if digits == 0 || !body[after..].starts_with(MIDDLE) {
            out.extend_from_slice(&body[pos..digits_from]);
            pos = digits_from;
            continue;
        }
        let Some(end) = find(&body[close..], b"\"}") else {
            break;
        };
        out.extend_from_slice(&body[pos..start]);
        out.extend_from_slice(b"\"total\":");
        out.extend_from_slice(&body[digits_from..after]);
        pos = close + end + 2;
        changed = true;
    }
    if !changed {
        return None;
    }
    out.extend_from_slice(&body[pos..]);
    Some(out)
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
    }
}
