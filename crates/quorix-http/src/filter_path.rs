//! Zero-DOM streaming `filter_path` engine and `pretty=true` JSON formatter built
//! directly on `sonic_rs::parser::Parser<Read<'_>>` (zero `Value` allocations).

use quorix_common::{QuorixError, QuorixResult};
use sonic_rs::Read;
use sonic_rs::parser::{Parser, Reference};
use sonic_rs::reader::Reader as _;

use crate::sax::MAX_JSON_DEPTH;
use crate::sax::parser::{parsing_error, sonic_parsing_error, validate_whole_buffer_utf8};

#[derive(Debug, Clone, PartialEq, Eq)]
enum Segment {
    Literal(String),
    SingleStar,
    DoubleStar,
    Glob(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PathPattern {
    segments: Vec<Segment>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PatternEval {
    is_matched: bool,
    can_match_descendant: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PathDecision {
    inc_matched: bool,
    inc_desc: bool,
    exc_matched: bool,
}

/// Compiled OpenSearch `filter_path` expression supporting comma-separated includes,
/// `-` excludes (exclude always wins over include), single-segment `*`, glob `*`
/// (e.g., `hits.hits._*`), recursive `**`, and `\.` escaped literal dots.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FilterPath {
    includes: Vec<PathPattern>,
    excludes: Vec<PathPattern>,
}

impl FilterPath {
    /// Returns an empty filter that preserves every field.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            includes: Vec::new(),
            excludes: Vec::new(),
        }
    }

    /// Compiles a slice of `filter_path` pattern strings (each entry may also be comma-separated).
    pub fn parse(patterns: &[String]) -> QuorixResult<Self> {
        let mut includes = Vec::new();
        let mut excludes = Vec::new();

        for raw_entry in patterns {
            for raw_pattern in raw_entry.split(',') {
                if raw_pattern.is_empty() {
                    continue;
                }
                let (is_exclude, body) = match raw_pattern.strip_prefix('-') {
                    Some(rest) => {
                        if rest.is_empty() {
                            return Err(QuorixError::IllegalArgument {
                                reason: "invalid empty exclude pattern [-] in filter_path"
                                    .to_owned(),
                            });
                        }
                        (true, rest)
                    }
                    None => (false, raw_pattern),
                };

                let compiled = compile_pattern(body)?;
                if is_exclude {
                    excludes.push(compiled);
                } else {
                    includes.push(compiled);
                }
            }
        }

        Ok(Self { includes, excludes })
    }

    /// Returns `true` when this filter contains no include or exclude patterns.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.includes.is_empty() && self.excludes.is_empty()
    }

    /// Applies this compiled filter to a JSON response buffer using streaming SAX traversal.
    pub fn filter_json(&self, bytes: &[u8], pretty: bool) -> QuorixResult<Vec<u8>> {
        let mut parser = Parser::new(Read::from(bytes));
        validate_whole_buffer_utf8(&parser, bytes)?;

        let root_byte = parser.skip_space_peek().ok_or_else(|| {
            parsing_error(bytes, parser.offset(), "unexpected EOF in JSON payload")
        })?;

        let mut out = Vec::with_capacity(if pretty {
            bytes.len().saturating_add(bytes.len() / 2)
        } else {
            bytes.len()
        });
        let mut str_buf = Vec::with_capacity(64);
        let mut path: Vec<String> = Vec::with_capacity(8);

        let root_decision = self.eval(&[]);
        let emitted = emit_value(
            &mut parser,
            bytes,
            self,
            pretty,
            0,
            &mut path,
            root_decision,
            &mut out,
            &mut str_buf,
        )?;

        if parser.skip_space().is_some() {
            return Err(parsing_error(
                bytes,
                parser.offset().saturating_sub(1),
                "trailing characters after JSON document",
            ));
        }

        if !emitted {
            out.clear();
            match root_byte {
                b'{' => out.extend_from_slice(b"{}"),
                b'[' => out.extend_from_slice(b"[]"),
                _ => out.extend_from_slice(b"null"),
            }
        }

        if pretty {
            out.push(b'\n');
        }

        Ok(out)
    }

    fn eval(&self, path: &[&str]) -> PathDecision {
        let mut exc_matched = false;
        for pat in &self.excludes {
            if eval_pattern(&pat.segments, path).is_matched {
                exc_matched = true;
                break;
            }
        }

        let (inc_matched, inc_desc) = if self.includes.is_empty() {
            (true, false)
        } else {
            let mut matched = false;
            let mut desc = false;
            for pat in &self.includes {
                let res = eval_pattern(&pat.segments, path);
                matched |= res.is_matched;
                desc |= res.can_match_descendant;
                if matched && desc {
                    break;
                }
            }
            (matched, desc)
        };

        PathDecision {
            inc_matched,
            inc_desc,
            exc_matched,
        }
    }
}

/// Filters a JSON response payload according to `patterns` and optionally formats with
/// 2-space indentation and a trailing newline when `pretty` is `true`.
pub fn filter_json_response(
    bytes: &[u8],
    patterns: &[String],
    pretty: bool,
) -> QuorixResult<Vec<u8>> {
    let filter = FilterPath::parse(patterns)?;
    filter.filter_json(bytes, pretty)
}

/// Formats a valid JSON byte slice with 2-space indentation and a trailing newline.
pub fn format_json_pretty(bytes: &[u8]) -> QuorixResult<Vec<u8>> {
    FilterPath::empty().filter_json(bytes, true)
}

fn compile_pattern(body: &str) -> QuorixResult<PathPattern> {
    let mut raw_segments = Vec::new();
    let mut current = String::new();
    let mut chars = body.chars();

    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                let escaped = chars.next().ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("trailing escape character in filter_path pattern [{body}]"),
                })?;
                current.push(escaped);
            }
            '.' => {
                if current.is_empty() {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("empty segment in filter_path pattern [{body}]"),
                    });
                }
                raw_segments.push(std::mem::take(&mut current));
            }
            other => current.push(other),
        }
    }

    if current.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("empty segment in filter_path pattern [{body}]"),
        });
    }
    raw_segments.push(current);

    let mut segments = Vec::with_capacity(raw_segments.len());
    for seg in raw_segments {
        let kind = if seg == "**" {
            if matches!(segments.last(), Some(Segment::DoubleStar)) {
                continue;
            }
            Segment::DoubleStar
        } else if seg == "*" {
            Segment::SingleStar
        } else if seg.as_bytes().contains(&b'*') {
            Segment::Glob(seg)
        } else {
            Segment::Literal(seg)
        };
        segments.push(kind);
    }

    Ok(PathPattern { segments })
}

/// Linear-memory two-pointer wildcard matcher supporting `*` (zero or more bytes).
fn match_glob(pat: &[u8], text: &[u8]) -> bool {
    let (mut p, mut t) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0usize;

    while t < text.len() {
        if p < pat.len() && pat[p] == text[t] {
            p += 1;
            t += 1;
        } else if p < pat.len() && pat[p] == b'*' {
            star_idx = Some(p);
            match_idx = t;
            p += 1;
        } else if let Some(star) = star_idx {
            p = star + 1;
            match_idx += 1;
            t = match_idx;
        } else {
            return false;
        }
    }

    while p < pat.len() && pat[p] == b'*' {
        p += 1;
    }

    p == pat.len()
}

fn segment_matches(seg: &Segment, value: &str) -> bool {
    match seg {
        Segment::Literal(lit) => lit == value,
        Segment::SingleStar | Segment::DoubleStar => true,
        Segment::Glob(glob) => match_glob(glob.as_bytes(), value.as_bytes()),
    }
}

/// Polynomial DP evaluating whether `path` (or any ancestor prefix) matches `pattern`
/// and whether some extension of `path` can still match `pattern`.
fn eval_pattern(pattern: &[Segment], path: &[&str]) -> PatternEval {
    let m = pattern.len();
    let mut dp = vec![false; m + 1];
    let mut next = vec![false; m + 1];
    dp[0] = true;

    // Epsilon closure across `**`.
    for j in 0..m {
        if dp[j] && matches!(pattern[j], Segment::DoubleStar) {
            dp[j + 1] = true;
        }
    }

    let mut is_matched = dp[m];
    for &part in path {
        next.fill(false);
        for j in 0..m {
            if !dp[j] {
                continue;
            }
            match &pattern[j] {
                Segment::DoubleStar => {
                    next[j] = true;
                    next[j + 1] = true;
                }
                seg => {
                    if segment_matches(seg, part) {
                        next[j + 1] = true;
                    }
                }
            }
        }
        for j in 0..m {
            if next[j] && matches!(pattern[j], Segment::DoubleStar) {
                next[j + 1] = true;
            }
        }
        std::mem::swap(&mut dp, &mut next);
        is_matched |= dp[m];
    }

    let can_match_descendant = dp[..m].iter().any(|&reachable| reachable);
    PatternEval {
        is_matched,
        can_match_descendant,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_value<'a>(
    parser: &mut Parser<Read<'a>>,
    input: &'a [u8],
    filter: &FilterPath,
    pretty: bool,
    depth: usize,
    path: &mut Vec<String>,
    decision: PathDecision,
    out: &mut Vec<u8>,
    str_buf: &mut Vec<u8>,
) -> QuorixResult<bool> {
    let Some(first) = parser.skip_space_peek() else {
        return Err(parsing_error(
            input,
            parser.offset(),
            "unexpected EOF while parsing JSON value",
        ));
    };

    if decision.exc_matched || (!decision.inc_matched && !decision.inc_desc) {
        parser
            .skip_one(true)
            .map_err(|err| sonic_parsing_error(input, &err))?;
        return Ok(false);
    }

    match first {
        b'{' => {
            if depth >= MAX_JSON_DEPTH {
                return Err(parsing_error(
                    input,
                    parser.offset(),
                    format!("JSON nesting depth exceeded maximum ({MAX_JSON_DEPTH})"),
                ));
            }
            parser.read.eat(1);
            let obj_start = out.len();
            out.push(b'{');

            let mut had_any_fields = false;
            let mut emitted_fields = 0usize;

            match parser.skip_space_peek() {
                Some(b'}') => {
                    parser.read.eat(1);
                }
                Some(b'"') => loop {
                    had_any_fields = true;
                    let key_start = parser.offset();
                    parser.read.eat(1);
                    let key_ref = parser
                        .parse_str(str_buf)
                        .map_err(|err| sonic_parsing_error(input, &err))?;
                    let key_end = parser.offset();
                    let raw_key = &input[key_start..key_end];
                    let unescaped_key = match key_ref {
                        Reference::Borrowed(s) | Reference::Copied(s) => s.to_owned(),
                    };

                    match parser.skip_space() {
                        Some(b':') => {}
                        Some(_) => {
                            return Err(parsing_error(
                                input,
                                parser.offset().saturating_sub(1),
                                "expected `:` after object key",
                            ));
                        }
                        None => {
                            return Err(parsing_error(
                                input,
                                parser.offset(),
                                "unexpected EOF while expecting `:`",
                            ));
                        }
                    }

                    path.push(unescaped_key);
                    let path_refs: Vec<&str> = path.iter().map(String::as_str).collect();
                    let child_decision = filter.eval(&path_refs);
                    drop(path_refs);

                    if child_decision.exc_matched
                        || (!child_decision.inc_matched && !child_decision.inc_desc)
                    {
                        parser
                            .skip_one(true)
                            .map_err(|err| sonic_parsing_error(input, &err))?;
                    } else {
                        let checkpoint = out.len();
                        if emitted_fields > 0 {
                            out.push(b',');
                        }
                        if pretty {
                            push_indent(out, depth + 1);
                        }
                        out.extend_from_slice(raw_key);
                        if pretty {
                            out.extend_from_slice(b": ");
                        } else {
                            out.push(b':');
                        }

                        let kept = emit_value(
                            parser,
                            input,
                            filter,
                            pretty,
                            depth + 1,
                            path,
                            child_decision,
                            out,
                            str_buf,
                        )?;
                        if kept {
                            emitted_fields += 1;
                        } else {
                            out.truncate(checkpoint);
                        }
                    }

                    let _ = path.pop();

                    match parser.skip_space() {
                        Some(b'}') => break,
                        Some(b',') => match parser.skip_space_peek() {
                            Some(b'"') => {}
                            Some(_) => {
                                return Err(parsing_error(
                                    input,
                                    parser.offset(),
                                    "expected object key after `,`",
                                ));
                            }
                            None => {
                                return Err(parsing_error(
                                    input,
                                    parser.offset(),
                                    "unexpected EOF after `,` in JSON object",
                                ));
                            }
                        },
                        Some(_) => {
                            return Err(parsing_error(
                                input,
                                parser.offset().saturating_sub(1),
                                "expected `,` or `}` in JSON object",
                            ));
                        }
                        None => {
                            return Err(parsing_error(
                                input,
                                parser.offset(),
                                "unexpected EOF while expecting `,` or `}` in JSON object",
                            ));
                        }
                    }
                },
                Some(_) => {
                    return Err(parsing_error(
                        input,
                        parser.offset(),
                        "expected object key or `}`",
                    ));
                }
                None => {
                    return Err(parsing_error(
                        input,
                        parser.offset(),
                        "unexpected EOF while expecting object key or `}`",
                    ));
                }
            }

            if emitted_fields > 0 {
                if pretty {
                    push_indent(out, depth);
                }
                out.push(b'}');
                Ok(true)
            } else if !had_any_fields && decision.inc_matched && !decision.exc_matched {
                out.push(b'}');
                Ok(true)
            } else {
                out.truncate(obj_start);
                Ok(false)
            }
        }
        b'[' => {
            if depth >= MAX_JSON_DEPTH {
                return Err(parsing_error(
                    input,
                    parser.offset(),
                    format!("JSON nesting depth exceeded maximum ({MAX_JSON_DEPTH})"),
                ));
            }
            parser.read.eat(1);
            let arr_start = out.len();
            out.push(b'[');

            let mut had_any_elems = false;
            let mut emitted_elems = 0usize;

            match parser.skip_space_peek() {
                Some(b']') => {
                    parser.read.eat(1);
                }
                Some(_) => loop {
                    had_any_elems = true;
                    let checkpoint = out.len();
                    if emitted_elems > 0 {
                        out.push(b',');
                    }
                    if pretty {
                        push_indent(out, depth + 1);
                    }

                    let kept = emit_value(
                        parser,
                        input,
                        filter,
                        pretty,
                        depth + 1,
                        path,
                        decision,
                        out,
                        str_buf,
                    )?;
                    if kept {
                        emitted_elems += 1;
                    } else {
                        out.truncate(checkpoint);
                    }

                    match parser.skip_space() {
                        Some(b']') => break,
                        Some(b',') => {}
                        Some(_) => {
                            return Err(parsing_error(
                                input,
                                parser.offset().saturating_sub(1),
                                "expected `,` or `]` in JSON array",
                            ));
                        }
                        None => {
                            return Err(parsing_error(
                                input,
                                parser.offset(),
                                "unexpected EOF while expecting `,` or `]` in JSON array",
                            ));
                        }
                    }
                },
                None => {
                    return Err(parsing_error(
                        input,
                        parser.offset(),
                        "unexpected EOF while expecting array element or `]`",
                    ));
                }
            }

            if emitted_elems > 0 {
                if pretty {
                    push_indent(out, depth);
                }
                out.push(b']');
                Ok(true)
            } else if !had_any_elems && decision.inc_matched && !decision.exc_matched {
                out.push(b']');
                Ok(true)
            } else {
                out.truncate(arr_start);
                Ok(false)
            }
        }
        b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n' => {
            let (raw, _) = parser
                .skip_one(true)
                .map_err(|err| sonic_parsing_error(input, &err))?;
            if decision.inc_matched && !decision.exc_matched {
                out.extend_from_slice(raw);
                Ok(true)
            } else {
                Ok(false)
            }
        }
        _ => Err(parsing_error(input, parser.offset(), "invalid JSON value")),
    }
}

#[inline]
fn push_indent(out: &mut Vec<u8>, depth: usize) {
    out.push(b'\n');
    for _ in 0..depth {
        out.extend_from_slice(b"  ");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &[u8] = br#"{"took":5,"version":{"number":"3.10.1","lucene_version":"10.6.0","build_snapshot":false},"hits":{"total":{"value":2},"hits":[{"_id":"1","_score":1.5,"_source":{"title":"a","secret":"x"}},{"_id":"2","_score":0.8,"_source":{"title":"b"}}]},"empty_obj":{},"u64_max":18446744073709551615,"i64_min":-9223372036854775808}"#;

    #[test]
    fn includes_excludes_and_exclude_wins_precedence() {
        let out = filter_json_response(
            SAMPLE,
            &["hits.hits._id,-hits.hits._source".to_owned()],
            false,
        )
        .expect("filter");
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            r#"{"hits":{"hits":[{"_id":"1"},{"_id":"2"}]}}"#
        );

        let out = filter_json_response(
            SAMPLE,
            &["hits.hits._*,-hits.hits._source".to_owned()],
            false,
        )
        .expect("glob + exclude");
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            r#"{"hits":{"hits":[{"_id":"1","_score":1.5},{"_id":"2","_score":0.8}]}}"#
        );

        // Exclude wins even when exact include matches the same path.
        let out = filter_json_response(
            SAMPLE,
            &["version.number,-version.number,version.lucene_version".to_owned()],
            false,
        )
        .expect("exclude wins");
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            r#"{"version":{"lucene_version":"10.6.0"}}"#
        );
    }

    #[test]
    fn single_star_double_star_exclusions_only_and_empty_pruning() {
        let out = filter_json_response(SAMPLE, &["version.*".to_owned()], false).unwrap();
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            r#"{"version":{"number":"3.10.1","lucene_version":"10.6.0","build_snapshot":false}}"#
        );

        let nested = br#"{"id":"root","a":{"id":"nested","b":{"other":1},"c":{"id":"deep"}}}"#;
        let out = filter_json_response(nested, &["**.id".to_owned()], false).unwrap();
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            r#"{"id":"root","a":{"id":"nested","c":{"id":"deep"}}}"#
        );

        let out = filter_json_response(
            SAMPLE,
            &["-hits,-version,-empty_obj,-u64_max,-i64_min".to_owned()],
            false,
        )
        .unwrap();
        assert_eq!(std::str::from_utf8(&out).unwrap(), r#"{"took":5}"#);

        // Non-matching filter prunes empty containers cleanly to {}.
        let out = filter_json_response(SAMPLE, &["does.not.exist".to_owned()], false).unwrap();
        assert_eq!(std::str::from_utf8(&out).unwrap(), "{}");

        // Arrays containing non-matching scalars/objects are pruned cleanly.
        let arr_doc = br#"{"a":[1,"x",{},{"k":42},{"other":9}]}"#;
        let out = filter_json_response(arr_doc, &["a.k".to_owned()], false).unwrap();
        assert_eq!(std::str::from_utf8(&out).unwrap(), r#"{"a":[{"k":42}]}"#);

        // Explicitly matched empty object is preserved.
        let out = filter_json_response(SAMPLE, &["empty_obj".to_owned()], false).unwrap();
        assert_eq!(std::str::from_utf8(&out).unwrap(), r#"{"empty_obj":{}}"#);
    }

    #[test]
    fn lossless_numbers_escaped_keys_pretty_and_validation_errors() {
        let out = filter_json_response(SAMPLE, &["u64_max,i64_min".to_owned()], false).unwrap();
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            r#"{"u64_max":18446744073709551615,"i64_min":-9223372036854775808}"#
        );

        let escaped = br#"{"st\u0061tus":200,"other":1}"#;
        let out = filter_json_response(escaped, &["status".to_owned()], false).unwrap();
        assert_eq!(std::str::from_utf8(&out).unwrap(), r#"{"st\u0061tus":200}"#);

        let pretty = format_json_pretty(br#"{"a":1,"b":[2,{"c":"hi"}]}"#).unwrap();
        assert_eq!(
            std::str::from_utf8(&pretty).unwrap(),
            "{\n  \"a\": 1,\n  \"b\": [\n    2,\n    {\n      \"c\": \"hi\"\n    }\n  ]\n}\n"
        );

        assert_eq!(
            std::str::from_utf8(&format_json_pretty(b"{}").unwrap()).unwrap(),
            "{}\n"
        );

        // Invalid patterns rejected.
        for bad in ["-", ".a", "a.", "a..b", "a\\"] {
            assert!(
                FilterPath::parse(&[bad.to_owned()]).is_err(),
                "expected error for pattern [{bad}]"
            );
        }

        // Invalid JSON rejected.
        assert!(format_json_pretty(br#"{"unterminated":1"#).is_err());
        assert!(format_json_pretty(br#"{"a":1} trailing"#).is_err());
    }
}
