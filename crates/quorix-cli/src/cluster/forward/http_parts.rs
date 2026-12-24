//! Small helpers on requests and answers that the forwarding code shares.

use std::time::Duration;

use quorix_common::NodeId;
use quorix_http::cluster_service::{NodeHttpRequest, NodeHttpResponse};
use quorix_http::{FullBytesBody, HttpRequestContext, Response};

use super::cursor_ids::{IdKind, prefix_answer};

/// Headers that belong to one connection and are never copied from an answer.
const HOP_HEADERS: [&str; 6] = [
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "content-encoding",
    "upgrade",
];

/// Value of the query parameter `key`, undecoded.
#[must_use]
pub fn query_value<'a>(query: Option<&'a str>, key: &str) -> Option<&'a str> {
    query?.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        (k == key).then_some(v)
    })
}

/// Parses `500ms`, `30s`, `1m`, `2h`, `1d`.
#[must_use]
pub fn parse_duration(text: &str) -> Option<Duration> {
    let text = text.trim();
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    let (number, unit) = text.split_at(digits);
    let n: u64 = number.parse().ok()?;
    let millis = match unit {
        "ms" => n,
        "s" | "" => n.checked_mul(1_000)?,
        "m" => n.checked_mul(60_000)?,
        "h" => n.checked_mul(3_600_000)?,
        "d" => n.checked_mul(86_400_000)?,
        _ => return None,
    };
    Some(Duration::from_millis(millis))
}

/// Decodes `%XX` sequences; text that is not valid UTF-8 afterwards stays as it was.
#[must_use]
pub fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && let Some(hex) = text.get(i + 1..i + 3)
            && let Ok(byte) = u8::from_str_radix(hex, 16)
        {
            out.push(byte);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_owned())
}

/// Encodes everything but unreserved characters.
#[must_use]
pub fn percent_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Gives the parameter `name` of the query another value.
#[must_use]
pub fn replace_parameter(path_and_query: &str, name: &str, to: &str) -> String {
    let Some((path, query)) = path_and_query.split_once('?') else {
        return path_and_query.to_owned();
    };
    let parts: Vec<String> = query
        .split('&')
        .map(|part| match part.split_once('=') {
            Some((key, _)) if key == name => format!("{name}={}", percent_encode(to)),
            _ => part.to_owned(),
        })
        .collect();
    format!("{path}?{}", parts.join("&"))
}

/// Replaces the path segment whose decoded value is `from` by `to`.
#[must_use]
pub fn replace_path_id(path_and_query: &str, from: &str, to: &str) -> String {
    let (path, query) = match path_and_query.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (path_and_query, None),
    };
    let mut replaced = false;
    let segments: Vec<String> = path
        .split('/')
        .map(|segment| {
            if !replaced && !segment.is_empty() && percent_decode(segment) == from {
                replaced = true;
                percent_encode(to)
            } else {
                segment.to_owned()
            }
        })
        .collect();
    let mut out = segments.join("/");
    if let Some(q) = query {
        out.push('?');
        out.push_str(q);
    }
    out
}

/// The request as another node can run it.
#[must_use]
pub fn node_request(ctx: &HttpRequestContext, timeout: Duration) -> NodeHttpRequest {
    let path = ctx
        .uri
        .path_and_query()
        .map_or_else(|| ctx.uri.path().to_owned(), |pq| pq.as_str().to_owned());
    let headers: Vec<(String, String)> = ctx
        .headers
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|v| (name.as_str().to_owned(), v.to_owned()))
        })
        .collect();
    NodeHttpRequest {
        method: ctx.method.as_str().to_owned(),
        path,
        node_identity: NodeHttpRequest::identity_of(&headers),
        headers,
        body: ctx.body.clone(),
        timeout,
    }
}

/// An HTTP answer made from the answer of another node. A cursor id in it gets the prefix of
/// that node.
#[must_use]
pub fn to_response(
    answer: NodeHttpResponse,
    cursor: Option<(IdKind, &NodeId)>,
) -> Response<FullBytesBody> {
    let NodeHttpResponse {
        status,
        headers,
        body,
    } = answer;
    let mut body: Vec<u8> = body.to_vec();
    if let Some((kind, node)) = cursor
        && (200..300).contains(&status)
        && let Ok(text) = std::str::from_utf8(&body)
        && let Some(new) = prefix_answer(text, kind, node)
    {
        body = new.into_bytes();
    }
    let mut builder = Response::builder().status(status);
    for (name, value) in &headers {
        if HOP_HEADERS.contains(&name.to_ascii_lowercase().as_str()) {
            continue;
        }
        // A header that cannot be built is dropped; the answer is still the node's answer.
        if Response::builder()
            .header(name.as_str(), value.as_str())
            .body(())
            .is_ok()
        {
            builder = builder.header(name.as_str(), value.as_str());
        }
    }
    builder
        .body(FullBytesBody::new(body))
        .unwrap_or_else(|_| Response::new(FullBytesBody::empty()))
}

/// Gives a cursor id in the body of a local answer the prefix of this node.
#[must_use]
pub fn prefix_local(
    response: Response<FullBytesBody>,
    kind: IdKind,
    node: &NodeId,
) -> Response<FullBytesBody> {
    if !response.status().is_success() {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let bytes = body.into_bytes();
    let new = std::str::from_utf8(&bytes)
        .ok()
        .and_then(|text| prefix_answer(text, kind, node));
    match new {
        Some(text) => {
            parts.headers.remove("content-length");
            Response::from_parts(parts, FullBytesBody::new(text.into_bytes()))
        }
        None => Response::from_parts(parts, FullBytesBody::new(bytes)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_parse() {
        assert_eq!(parse_duration("500ms"), Some(Duration::from_millis(500)));
        assert_eq!(parse_duration("30s"), Some(Duration::from_secs(30)));
        assert_eq!(parse_duration("2m"), Some(Duration::from_secs(120)));
        assert_eq!(parse_duration("1d"), Some(Duration::from_secs(86_400)));
        assert_eq!(parse_duration("soon"), None);
        assert_eq!(parse_duration(""), None);
    }

    #[test]
    fn query_values_are_found_by_key() {
        assert_eq!(query_value(Some("a=1&scroll=1m&b"), "scroll"), Some("1m"));
        assert_eq!(query_value(Some("a=1&b"), "b"), Some(""));
        assert_eq!(query_value(Some("a=1"), "scroll"), None);
        assert_eq!(query_value(None, "a"), None);
    }

    #[test]
    fn a_parameter_gets_another_value() {
        assert_eq!(
            replace_parameter(
                "/_search/scroll?scroll=1m&scroll_id=n1~a",
                "scroll_id",
                "a="
            ),
            "/_search/scroll?scroll=1m&scroll_id=a%3D"
        );
        assert_eq!(replace_parameter("/a", "b", "c"), "/a");
    }

    #[test]
    fn path_ids_are_replaced_whatever_their_encoding() {
        let encoded = percent_encode("n1~DXF1/ZX+==");
        let path = format!("/_search/scroll/{encoded}?pretty=true");
        assert_eq!(
            replace_path_id(&path, "n1~DXF1/ZX+==", "DXF1/ZX+=="),
            "/_search/scroll/DXF1%2FZX%2B%3D%3D?pretty=true"
        );
        assert_eq!(replace_path_id("/a/b", "x", "y"), "/a/b");
    }

    #[test]
    fn percent_round_trip() {
        let text = "a b/ü~";
        assert_eq!(percent_decode(&percent_encode(text)), text);
        assert_eq!(percent_decode("100%"), "100%");
    }
}
