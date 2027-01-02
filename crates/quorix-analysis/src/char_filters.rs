//! OpenSearch 3.10.1 / Lucene 10.6.0 character filters with exact cumulative UTF-16
//! offset correction maps (`html_strip`, Aho-Corasick `mapping`, `pattern_replace`).
//!
//! Pure safe Rust (`#![deny(unsafe_code)]`) with zero new external crates.

use std::collections::{BTreeMap, VecDeque};

use quorix_common::{QuorixError, QuorixResult};
use regex::{Regex, RegexBuilder};

use crate::pipeline::CharFilter;
use crate::utf16::{OffsetCorrector, utf8_to_utf16_len};

/// Built-in OpenSearch `html_strip` character filter.
///
/// Strips HTML comments (`<!-- ... -->`), `<script>`/`<style>` element bodies, declarations
/// (`<!...>`), processing instructions (`<?...?>`), and HTML tags (respecting `escaped_tags`),
/// decodes standard named and numeric HTML entities (`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`,
/// `&#...;`, `&#x...;`), and records exact cumulative UTF-16 offset corrections.
#[derive(Debug, Clone)]
pub struct HtmlStripCharFilter {
    escaped_tags: Vec<String>,
    modern: bool,
}

impl Default for HtmlStripCharFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl HtmlStripCharFilter {
    /// Creates an `html_strip` filter with no escaped tags.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            escaped_tags: Vec::new(),
            modern: true,
        }
    }

    /// Creates an `html_strip` filter preserving tags whose ASCII-lowercased name appears in
    /// `escaped_tags` (for example `["b", "i"]`).
    #[must_use]
    pub fn with_escaped_tags<I, S>(escaped_tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self::with_escaped_tags_version(escaped_tags, crate::CURRENT_ANALYSIS_VERSION)
    }

    /// Creates an `html_strip` filter for the given index analysis version.
    #[must_use]
    pub fn with_escaped_tags_version<I, S>(escaped_tags: I, version: u32) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let normalized = escaped_tags
            .into_iter()
            .map(|t| t.as_ref().trim().to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        Self {
            escaped_tags: normalized,
            modern: version >= crate::CURRENT_ANALYSIS_VERSION,
        }
    }

    /// Returns the configured lowercase escaped tag names.
    #[must_use]
    pub fn escaped_tags(&self) -> &[String] {
        &self.escaped_tags
    }

    fn is_escaped(&self, tag_name: &str) -> bool {
        if self.escaped_tags.is_empty() {
            return false;
        }
        self.escaped_tags
            .iter()
            .any(|escaped| escaped.eq_ignore_ascii_case(tag_name))
    }
}

impl CharFilter for HtmlStripCharFilter {
    fn apply(&self, input: &str, out: &mut String, offsets: &mut OffsetCorrector) {
        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut cursor = 0usize;
        let mut out_utf16 = 0u32;

        while cursor < len {
            let b = bytes[cursor];
            if b == b'<' {
                let tail = &input[cursor..];
                // 1. HTML comment: <!-- ... -->
                if let Some(after_comment) = tail.strip_prefix("<!--") {
                    let end = after_comment
                        .find("-->")
                        .map_or(len, |rel| cursor + 4 + rel + 3);
                    let orig_utf16 = utf8_to_utf16_len(&input[cursor..end]);
                    offsets.record_replacement(out_utf16, orig_utf16, 0);
                    cursor = end;
                    continue;
                }

                // 2. CDATA section: <![CDATA[ ... ]]>
                if let Some(after_cdata) = tail.strip_prefix("<![CDATA[")
                    && let Some(rel) = after_cdata.find("]]>")
                {
                    let cdata_content_start = cursor + 9;
                    let cdata_content_end = cdata_content_start + rel;
                    let full_end = cdata_content_end + 3;
                    // Strip "<![CDATA["
                    offsets.record_replacement(out_utf16, 9, 0);
                    let inner = &input[cdata_content_start..cdata_content_end];
                    out.push_str(inner);
                    out_utf16 = out_utf16.saturating_add(utf8_to_utf16_len(inner));
                    // Strip "]]>"
                    offsets.record_replacement(out_utf16, 3, 0);
                    cursor = full_end;
                    continue;
                }

                // 3. Processing instruction <?...?> or declaration <!...>
                if let Some(after_pi) = tail.strip_prefix("<?")
                    && let Some(rel) = after_pi.find("?>")
                {
                    let end = cursor + 2 + rel + 2;
                    let orig_utf16 = utf8_to_utf16_len(&input[cursor..end]);
                    offsets.record_replacement(out_utf16, orig_utf16, 0);
                    cursor = end;
                    continue;
                }
                if let Some(after_decl) = tail.strip_prefix("<!")
                    && let Some(rel) = find_tag_end(after_decl, self.modern, false)
                {
                    let end = cursor + 2 + rel + 1;
                    let orig_utf16 = utf8_to_utf16_len(&input[cursor..end]);
                    offsets.record_replacement(out_utf16, orig_utf16, 0);
                    cursor = end;
                    continue;
                }

                // 4. Opening, closing, or self-closing HTML tag
                if let Some((tag_name, is_closing, tag_end_rel)) = parse_html_tag(tail, self.modern)
                {
                    if self.is_escaped(tag_name) {
                        let tag_slice = &input[cursor..cursor + tag_end_rel];
                        out.push_str(tag_slice);
                        out_utf16 = out_utf16.saturating_add(utf8_to_utf16_len(tag_slice));
                        cursor += tag_end_rel;
                        continue;
                    }

                    // Consume entire <script>...</script> or <style>...</style> block
                    if !is_closing
                        && (tag_name.eq_ignore_ascii_case("script")
                            || tag_name.eq_ignore_ascii_case("style"))
                    {
                        let after_open = cursor + tag_end_rel;
                        let is_self_closing = input[cursor..after_open].trim_end().ends_with("/>");
                        let block_end = if is_self_closing {
                            after_open
                        } else {
                            find_closing_raw_text_tag(&input[after_open..], tag_name)
                                .map_or(len, |rel| after_open + rel)
                        };
                        let orig_utf16 = utf8_to_utf16_len(&input[cursor..block_end]);
                        offsets.record_replacement(out_utf16, orig_utf16, 1);
                        out.push('\n');
                        out_utf16 = out_utf16.saturating_add(1);
                        cursor = block_end;
                        continue;
                    }

                    let tag_end = cursor + tag_end_rel;
                    let orig_utf16 = utf8_to_utf16_len(&input[cursor..tag_end]);
                    let repl = if is_block_tag(tag_name) { "\n" } else { "" };
                    let repl_utf16 = u32::try_from(repl.len()).unwrap_or(0);
                    offsets.record_replacement(out_utf16, orig_utf16, repl_utf16);
                    out.push_str(repl);
                    out_utf16 = out_utf16.saturating_add(repl_utf16);
                    cursor = tag_end;
                    continue;
                }
            } else if b == b'&'
                && let Some((decoded, consumed_bytes)) =
                    decode_html_entity(&input[cursor..], self.modern)
            {
                let orig_utf16 = utf8_to_utf16_len(&input[cursor..cursor + consumed_bytes]);
                let repl_utf16 = utf8_to_utf16_len(&decoded);
                offsets.record_replacement(out_utf16, orig_utf16, repl_utf16);
                out.push_str(&decoded);
                out_utf16 = out_utf16.saturating_add(repl_utf16);
                cursor += consumed_bytes;
                continue;
            }

            // Copy a single UTF-8 scalar value verbatim.
            let ch = input[cursor..].chars().next().unwrap_or('\0');
            out.push(ch);
            out_utf16 = out_utf16.saturating_add(u32::try_from(ch.len_utf16()).unwrap_or(1));
            cursor += ch.len_utf8();
        }
    }
}

fn find_tag_end(s: &str, modern: bool, require_eq_for_quote: bool) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut quote: Option<u8> = None;
    let mut quote_spanned_first_gt = false;
    let mut first_gt: Option<usize> = None;
    let mut last_non_ws: u8 = 0;
    for (idx, &b) in bytes.iter().enumerate() {
        if first_gt.is_none() && b == b'>' {
            first_gt = Some(idx);
            if modern && quote.is_some() {
                quote_spanned_first_gt = true;
            }
        }
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if (b == b'"' || b == b'\'')
            && (!modern || !require_eq_for_quote || last_non_ws == b'=')
        {
            quote = Some(b);
        } else if modern && require_eq_for_quote && b == b'<' {
            return first_gt;
        } else if b == b'>' {
            return Some(idx);
        }
        if !b.is_ascii_whitespace() {
            last_non_ws = b;
        }
    }
    if modern && (quote.is_some() || quote_spanned_first_gt) {
        return first_gt;
    }
    None
}

/// Parses an HTML tag starting at `tail[0] == '<'`.
///
/// Returns `(tag_name, is_closing, byte_len_including_gt)`.
fn parse_html_tag(tail: &str, modern: bool) -> Option<(&str, bool, usize)> {
    let bytes = tail.as_bytes();
    if bytes.len() < 3 || bytes[0] != b'<' {
        return None;
    }
    let (is_closing, name_start) = if bytes[1] == b'/' {
        (true, 2usize)
    } else {
        (false, 1usize)
    };
    if name_start >= bytes.len() || !bytes[name_start].is_ascii_alphabetic() {
        return None;
    }
    let mut idx = name_start + 1;
    while idx < bytes.len()
        && (bytes[idx].is_ascii_alphanumeric() || matches!(bytes[idx], b'-' | b'_' | b':'))
    {
        idx += 1;
    }
    let tag_name = &tail[name_start..idx];
    // Next byte must be '>', '/', or ASCII whitespace to be a valid HTML tag.
    if idx >= bytes.len() {
        return None;
    }
    let after_name = bytes[idx];
    if !matches!(
        after_name,
        b'>' | b'/' | b' ' | b'\t' | b'\n' | b'\r' | b'\x0C'
    ) {
        return None;
    }
    let rel_gt = find_tag_end(&tail[idx..], modern, true)?;
    Some((tag_name, is_closing, idx + rel_gt + 1))
}

/// Finds the byte offset immediately after the matching closing tag (`</script>` / `</style>`).
fn find_closing_raw_text_tag(s: &str, tag_name: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let tag_len = tag_name.len();
    let mut i = 0usize;
    while i + 2 + tag_len < bytes.len() {
        if bytes[i] == b'<'
            && bytes[i + 1] == b'/'
            && s.is_char_boundary(i + 2 + tag_len)
            && s[i + 2..i + 2 + tag_len].eq_ignore_ascii_case(tag_name)
        {
            let mut j = i + 2 + tag_len;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'>' {
                return Some(j + 1);
            }
        }
        i += 1;
    }
    None
}

fn is_block_tag(name: &str) -> bool {
    // Inline elements are dropped without a trace, every other tag becomes a line break.
    !matches!(
        name.to_ascii_lowercase().as_str(),
        "a" | "b"
            | "i"
            | "q"
            | "s"
            | "u"
            | "abbr"
            | "acronym"
            | "bdo"
            | "big"
            | "cite"
            | "code"
            | "dfn"
            | "em"
            | "font"
            | "img"
            | "input"
            | "kbd"
            | "label"
            | "samp"
            | "select"
            | "small"
            | "span"
            | "strike"
            | "strong"
            | "sub"
            | "sup"
            | "textarea"
            | "tt"
            | "var"
    )
}

/// Decodes a single HTML entity starting at `s[0] == '&'`.
///
/// Returns `(decoded_string, consumed_input_bytes)`.
fn decode_html_entity(s: &str, modern: bool) -> Option<(String, usize)> {
    let semi_rel = s[1..].find(';')?;
    // Limit entity length so a stray '&' doesn't scan the entire document.
    if semi_rel == 0 || semi_rel > 32 {
        return None;
    }
    let body = &s[1..1 + semi_rel];
    let consumed = semi_rel + 2;

    if let Some(rest) = body.strip_prefix('#') {
        let code_point =
            if let Some(hex) = rest.strip_prefix('x').or_else(|| rest.strip_prefix('X')) {
                u32::from_str_radix(hex, 16).ok()?
            } else {
                rest.parse::<u32>().ok()?
            };
        if modern && (0xD800..=0xDFFF).contains(&code_point) {
            return Some((String::new(), consumed));
        }
        let ch = char::from_u32(code_point)?;
        return Some((ch.to_string(), consumed));
    }

    let idx = HTML_ENTITIES
        .binary_search_by_key(&body, |&(name, _)| name)
        .ok()?;
    Some((HTML_ENTITIES[idx].1.to_string(), consumed))
}

/// HTML 4 character entities known to Lucene's `HTMLStripCharFilter`, sorted by name.
const HTML_ENTITIES: &[(&str, char)] = &[
    ("AElig", '\u{c6}'),
    ("AMP", '\u{26}'),
    ("Aacute", '\u{c1}'),
    ("Acirc", '\u{c2}'),
    ("Agrave", '\u{c0}'),
    ("Alpha", '\u{391}'),
    ("Aring", '\u{c5}'),
    ("Atilde", '\u{c3}'),
    ("Auml", '\u{c4}'),
    ("Beta", '\u{392}'),
    ("COPY", '\u{a9}'),
    ("Ccedil", '\u{c7}'),
    ("Chi", '\u{3a7}'),
    ("Dagger", '\u{2021}'),
    ("Delta", '\u{394}'),
    ("ETH", '\u{d0}'),
    ("Eacute", '\u{c9}'),
    ("Ecirc", '\u{ca}'),
    ("Egrave", '\u{c8}'),
    ("Epsilon", '\u{395}'),
    ("Eta", '\u{397}'),
    ("Euml", '\u{cb}'),
    ("GT", '\u{3e}'),
    ("Gamma", '\u{393}'),
    ("Iacute", '\u{cd}'),
    ("Icirc", '\u{ce}'),
    ("Igrave", '\u{cc}'),
    ("Iota", '\u{399}'),
    ("Iuml", '\u{cf}'),
    ("Kappa", '\u{39a}'),
    ("LT", '\u{3c}'),
    ("Lambda", '\u{39b}'),
    ("Mu", '\u{39c}'),
    ("Ntilde", '\u{d1}'),
    ("Nu", '\u{39d}'),
    ("OElig", '\u{152}'),
    ("Oacute", '\u{d3}'),
    ("Ocirc", '\u{d4}'),
    ("Ograve", '\u{d2}'),
    ("Omega", '\u{3a9}'),
    ("Omicron", '\u{39f}'),
    ("Oslash", '\u{d8}'),
    ("Otilde", '\u{d5}'),
    ("Ouml", '\u{d6}'),
    ("Phi", '\u{3a6}'),
    ("Pi", '\u{3a0}'),
    ("Prime", '\u{2033}'),
    ("Psi", '\u{3a8}'),
    ("QUOT", '\u{22}'),
    ("REG", '\u{ae}'),
    ("Rho", '\u{3a1}'),
    ("Scaron", '\u{160}'),
    ("Sigma", '\u{3a3}'),
    ("THORN", '\u{de}'),
    ("Tau", '\u{3a4}'),
    ("Theta", '\u{398}'),
    ("Uacute", '\u{da}'),
    ("Ucirc", '\u{db}'),
    ("Ugrave", '\u{d9}'),
    ("Upsilon", '\u{3a5}'),
    ("Uuml", '\u{dc}'),
    ("Xi", '\u{39e}'),
    ("Yacute", '\u{dd}'),
    ("Yuml", '\u{178}'),
    ("Zeta", '\u{396}'),
    ("aacute", '\u{e1}'),
    ("acirc", '\u{e2}'),
    ("acute", '\u{b4}'),
    ("aelig", '\u{e6}'),
    ("agrave", '\u{e0}'),
    ("alefsym", '\u{2135}'),
    ("alpha", '\u{3b1}'),
    ("amp", '\u{26}'),
    ("and", '\u{2227}'),
    ("ang", '\u{2220}'),
    ("apos", '\u{27}'),
    ("aring", '\u{e5}'),
    ("asymp", '\u{2248}'),
    ("atilde", '\u{e3}'),
    ("auml", '\u{e4}'),
    ("bdquo", '\u{201e}'),
    ("beta", '\u{3b2}'),
    ("brvbar", '\u{a6}'),
    ("bull", '\u{2022}'),
    ("cap", '\u{2229}'),
    ("ccedil", '\u{e7}'),
    ("cedil", '\u{b8}'),
    ("cent", '\u{a2}'),
    ("chi", '\u{3c7}'),
    ("circ", '\u{2c6}'),
    ("clubs", '\u{2663}'),
    ("cong", '\u{2245}'),
    ("copy", '\u{a9}'),
    ("crarr", '\u{21b5}'),
    ("cup", '\u{222a}'),
    ("curren", '\u{a4}'),
    ("dArr", '\u{21d3}'),
    ("dagger", '\u{2020}'),
    ("darr", '\u{2193}'),
    ("deg", '\u{b0}'),
    ("delta", '\u{3b4}'),
    ("diams", '\u{2666}'),
    ("divide", '\u{f7}'),
    ("eacute", '\u{e9}'),
    ("ecirc", '\u{ea}'),
    ("egrave", '\u{e8}'),
    ("empty", '\u{2205}'),
    ("emsp", '\u{2003}'),
    ("ensp", '\u{2002}'),
    ("epsilon", '\u{3b5}'),
    ("equiv", '\u{2261}'),
    ("eta", '\u{3b7}'),
    ("eth", '\u{f0}'),
    ("euml", '\u{eb}'),
    ("euro", '\u{20ac}'),
    ("exist", '\u{2203}'),
    ("fnof", '\u{192}'),
    ("forall", '\u{2200}'),
    ("frac12", '\u{bd}'),
    ("frac14", '\u{bc}'),
    ("frac34", '\u{be}'),
    ("frasl", '\u{2044}'),
    ("gamma", '\u{3b3}'),
    ("ge", '\u{2265}'),
    ("gt", '\u{3e}'),
    ("hArr", '\u{21d4}'),
    ("harr", '\u{2194}'),
    ("hearts", '\u{2665}'),
    ("hellip", '\u{2026}'),
    ("iacute", '\u{ed}'),
    ("icirc", '\u{ee}'),
    ("iexcl", '\u{a1}'),
    ("igrave", '\u{ec}'),
    ("image", '\u{2111}'),
    ("infin", '\u{221e}'),
    ("int", '\u{222b}'),
    ("iota", '\u{3b9}'),
    ("iquest", '\u{bf}'),
    ("isin", '\u{2208}'),
    ("iuml", '\u{ef}'),
    ("kappa", '\u{3ba}'),
    ("lArr", '\u{21d0}'),
    ("lambda", '\u{3bb}'),
    ("lang", '\u{2329}'),
    ("laquo", '\u{ab}'),
    ("larr", '\u{2190}'),
    ("lceil", '\u{2308}'),
    ("ldquo", '\u{201c}'),
    ("le", '\u{2264}'),
    ("lfloor", '\u{230a}'),
    ("lowast", '\u{2217}'),
    ("loz", '\u{25ca}'),
    ("lrm", '\u{200e}'),
    ("lsaquo", '\u{2039}'),
    ("lsquo", '\u{2018}'),
    ("lt", '\u{3c}'),
    ("macr", '\u{af}'),
    ("mdash", '\u{2014}'),
    ("micro", '\u{b5}'),
    ("middot", '\u{b7}'),
    ("minus", '\u{2212}'),
    ("mu", '\u{3bc}'),
    ("nabla", '\u{2207}'),
    ("nbsp", '\u{20}'),
    ("ndash", '\u{2013}'),
    ("ne", '\u{2260}'),
    ("ni", '\u{220b}'),
    ("not", '\u{ac}'),
    ("notin", '\u{2209}'),
    ("nsub", '\u{2284}'),
    ("ntilde", '\u{f1}'),
    ("nu", '\u{3bd}'),
    ("oacute", '\u{f3}'),
    ("ocirc", '\u{f4}'),
    ("oelig", '\u{153}'),
    ("ograve", '\u{f2}'),
    ("oline", '\u{203e}'),
    ("omega", '\u{3c9}'),
    ("omicron", '\u{3bf}'),
    ("oplus", '\u{2295}'),
    ("or", '\u{2228}'),
    ("ordf", '\u{aa}'),
    ("ordm", '\u{ba}'),
    ("oslash", '\u{f8}'),
    ("otilde", '\u{f5}'),
    ("otimes", '\u{2297}'),
    ("ouml", '\u{f6}'),
    ("para", '\u{b6}'),
    ("part", '\u{2202}'),
    ("permil", '\u{2030}'),
    ("perp", '\u{22a5}'),
    ("phi", '\u{3c6}'),
    ("pi", '\u{3c0}'),
    ("piv", '\u{3d6}'),
    ("plusmn", '\u{b1}'),
    ("pound", '\u{a3}'),
    ("prime", '\u{2032}'),
    ("prod", '\u{220f}'),
    ("prop", '\u{221d}'),
    ("psi", '\u{3c8}'),
    ("quot", '\u{22}'),
    ("rArr", '\u{21d2}'),
    ("radic", '\u{221a}'),
    ("rang", '\u{232a}'),
    ("raquo", '\u{bb}'),
    ("rarr", '\u{2192}'),
    ("rceil", '\u{2309}'),
    ("rdquo", '\u{201d}'),
    ("real", '\u{211c}'),
    ("reg", '\u{ae}'),
    ("rfloor", '\u{230b}'),
    ("rho", '\u{3c1}'),
    ("rlm", '\u{200f}'),
    ("rsaquo", '\u{203a}'),
    ("rsquo", '\u{2019}'),
    ("sbquo", '\u{201a}'),
    ("scaron", '\u{161}'),
    ("sdot", '\u{22c5}'),
    ("sect", '\u{a7}'),
    ("shy", '\u{ad}'),
    ("sigma", '\u{3c3}'),
    ("sigmaf", '\u{3c2}'),
    ("sim", '\u{223c}'),
    ("spades", '\u{2660}'),
    ("sub", '\u{2282}'),
    ("sube", '\u{2286}'),
    ("sum", '\u{2211}'),
    ("sup", '\u{2283}'),
    ("sup1", '\u{b9}'),
    ("sup2", '\u{b2}'),
    ("sup3", '\u{b3}'),
    ("supe", '\u{2287}'),
    ("szlig", '\u{df}'),
    ("tau", '\u{3c4}'),
    ("there4", '\u{2234}'),
    ("theta", '\u{3b8}'),
    ("thetasym", '\u{3d1}'),
    ("thinsp", '\u{2009}'),
    ("thorn", '\u{fe}'),
    ("tilde", '\u{2dc}'),
    ("times", '\u{d7}'),
    ("trade", '\u{2122}'),
    ("uArr", '\u{21d1}'),
    ("uacute", '\u{fa}'),
    ("uarr", '\u{2191}'),
    ("ucirc", '\u{fb}'),
    ("ugrave", '\u{f9}'),
    ("uml", '\u{a8}'),
    ("upsih", '\u{3d2}'),
    ("upsilon", '\u{3c5}'),
    ("uuml", '\u{fc}'),
    ("weierp", '\u{2118}'),
    ("xi", '\u{3be}'),
    ("yacute", '\u{fd}'),
    ("yen", '\u{a5}'),
    ("yuml", '\u{ff}'),
    ("zeta", '\u{3b6}'),
    ("zwj", '\u{200d}'),
    ("zwnj", '\u{200c}'),
];

// ============================================================================
// MappingCharFilter (Pure Safe Rust Aho-Corasick Longest-Leftmost)
// ============================================================================

#[derive(Debug, Clone)]
struct AcNode {
    /// Transitions stored sorted by byte for compact memory and binary search.
    edges: Vec<(u8, u32)>,
    /// Failure link used for linear-time multi-pattern scanning.
    fail: u32,
    /// Index of the pattern ending exactly at this node, if any.
    output: Option<usize>,
    /// Whether this node (or a failure ancestor) represents a matching pattern.
    has_match: bool,
}

impl AcNode {
    const fn new() -> Self {
        Self {
            edges: Vec::new(),
            fail: 0,
            output: None,
            has_match: false,
        }
    }

    fn get(&self, byte: u8) -> Option<u32> {
        self.edges
            .binary_search_by_key(&byte, |&(b, _)| b)
            .ok()
            .map(|idx| self.edges[idx].1)
    }

    fn get_or_insert(&mut self, byte: u8, next_id: u32) -> (u32, bool) {
        match self.edges.binary_search_by_key(&byte, |&(b, _)| b) {
            Ok(idx) => (self.edges[idx].1, false),
            Err(idx) => {
                self.edges.insert(idx, (byte, next_id));
                (next_id, true)
            }
        }
    }
}

#[derive(Debug, Clone)]
struct MappingPattern {
    key_utf8_len: usize,
    key_utf16_len: u32,
    value: String,
    value_utf16_len: u32,
}

/// Built-in OpenSearch `mapping` character filter backed by a pure safe Rust Aho-Corasick
/// automaton with longest-leftmost replacement semantics and exact cumulative UTF-16 offsets.
#[derive(Debug, Clone)]
pub struct MappingCharFilter {
    nodes: Vec<AcNode>,
    patterns: Vec<MappingPattern>,
}

impl MappingCharFilter {
    /// Constructs a [`MappingCharFilter`] from `(key, value)` pairs.
    ///
    /// Duplicate keys retain the last specified replacement. Empty keys return
    /// [`QuorixError::IllegalArgument`].
    pub fn new<I>(mappings: I) -> QuorixResult<Self>
    where
        I: IntoIterator<Item = (String, String)>,
    {
        let mut dedup: BTreeMap<String, String> = BTreeMap::new();
        for (key, val) in mappings {
            if key.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: "mapping char_filter key must not be empty".to_owned(),
                });
            }
            dedup.insert(key, val);
        }

        let mut nodes = vec![AcNode::new()];
        let mut patterns = Vec::with_capacity(dedup.len());

        for (key, val) in dedup {
            let pat_id = patterns.len();
            patterns.push(MappingPattern {
                key_utf8_len: key.len(),
                key_utf16_len: utf8_to_utf16_len(&key),
                value_utf16_len: utf8_to_utf16_len(&val),
                value: val,
            });

            let mut state = 0usize;
            for &b in key.as_bytes() {
                let next_candidate = u32::try_from(nodes.len()).unwrap_or(u32::MAX);
                let (next_state, inserted) = nodes[state].get_or_insert(b, next_candidate);
                if inserted {
                    nodes.push(AcNode::new());
                }
                state = next_state as usize;
            }
            nodes[state].output = Some(pat_id);
            nodes[state].has_match = true;
        }

        // Build BFS failure links for Aho-Corasick scanning.
        let mut queue = VecDeque::new();
        let root_edges: Vec<(u8, u32)> = nodes[0].edges.clone();
        for &(_, child) in &root_edges {
            nodes[child as usize].fail = 0;
            queue.push_back(child);
        }
        while let Some(u) = queue.pop_front() {
            let edges: Vec<(u8, u32)> = nodes[u as usize].edges.clone();
            let u_fail = nodes[u as usize].fail;
            for (byte, v) in edges {
                let mut f = u_fail;
                while f != 0 && nodes[f as usize].get(byte).is_none() {
                    f = nodes[f as usize].fail;
                }
                let fail_target = nodes[f as usize].get(byte).unwrap_or(0);
                nodes[v as usize].fail = fail_target;
                if nodes[fail_target as usize].has_match {
                    nodes[v as usize].has_match = true;
                }
                queue.push_back(v);
            }
        }

        Ok(Self { nodes, patterns })
    }

    /// Parses OpenSearch `"key => value"` mapping rules.
    ///
    /// Duplicate keys retain the last specified mapping.
    pub fn from_rules<I, S>(raw_rules: I) -> QuorixResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut pairs = Vec::new();
        for (line, rule) in raw_rules.into_iter().enumerate() {
            let text = rule.as_ref();
            if text.starts_with('#') && !text.contains("=>") {
                continue;
            }
            let Some((raw_key, raw_val)) = text.split_once("=>") else {
                return Err(QuorixError::Typed {
                    status: 500,
                    error_type: "runtime_exception".to_owned(),
                    reason: format!("Line [{}]: Invalid mapping rule : [{text}]", line + 1),
                    caused_by: None,
                });
            };
            let key = try_unescape_rule(raw_key.trim(), line + 1)?;
            let key = key.as_str();
            if key.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("invalid mapping rule [{text}]: key must not be empty"),
                });
            }
            let val = try_unescape_rule(raw_val.trim(), line + 1)?;
            pairs.push((key.to_owned(), val));
        }
        Self::new(pairs)
    }

    /// Finds the longest pattern matching strictly at `input[start..]`.
    #[inline]
    fn longest_match_at(&self, bytes: &[u8], start: usize) -> Option<&MappingPattern> {
        let mut state = 0usize;
        let mut best: Option<usize> = None;
        for &b in &bytes[start..] {
            let Some(next) = self.nodes[state].get(b) else {
                break;
            };
            state = next as usize;
            if let Some(pat_id) = self.nodes[state].output {
                best = Some(pat_id);
            }
        }
        best.map(|id| &self.patterns[id])
    }

    /// Returns the earliest leftmost match in `bytes[start..]` using longest-match tie breaking.
    fn next_leftmost_longest(
        &self,
        bytes: &[u8],
        start: usize,
    ) -> Option<(usize, &MappingPattern)> {
        let mut state = 0usize;
        let mut i = start;
        while i < bytes.len() {
            let b = bytes[i];
            while state != 0 && self.nodes[state].get(b).is_none() {
                state = self.nodes[state].fail as usize;
            }
            state = self.nodes[state].get(b).map_or(0, |n| n as usize);
            if self.nodes[state].has_match {
                // Find the earliest match start <= i that could be ending at or before i.
                // Check candidate start positions from `start` up to `i`? No: walk backwards only
                // up to the length of the longest pattern? Better: we only enter here once a match
                // exists ending at `i`, so the earliest possible start of a match containing `i` is
                // bounded by `i + 1 - max_pat_len`, and if we verify starting at `match_start`:
                // Actually checking trie root transitions directly from `start` is O(1) when no
                // root edge matches, and here we find the exact earliest start.
                let mut cand = self.earliest_match_start(bytes, start, i);
                // Re-scan forward from `cand` for the exact longest match starting at `cand`.
                if let Some(pat) = self.longest_match_at(bytes, cand) {
                    return Some((cand, pat));
                }
                cand += 1;
                while cand <= i {
                    if let Some(pat) = self.longest_match_at(bytes, cand) {
                        return Some((cand, pat));
                    }
                    cand += 1;
                }
            }
            i += 1;
        }
        None
    }

    /// Finds the earliest start index in `min_start..=end_inclusive` where any pattern starts.
    fn earliest_match_start(&self, bytes: &[u8], min_start: usize, end_inclusive: usize) -> usize {
        for pos in min_start..=end_inclusive {
            if self.longest_match_at(bytes, pos).is_some() {
                return pos;
            }
        }
        end_inclusive
    }
}

impl CharFilter for MappingCharFilter {
    fn apply(&self, input: &str, out: &mut String, offsets: &mut OffsetCorrector) {
        if self.patterns.is_empty() || input.is_empty() {
            out.push_str(input);
            return;
        }

        let bytes = input.as_bytes();
        let mut cursor = 0usize;
        let mut out_utf16 = 0u32;

        while cursor < bytes.len() {
            if let Some((match_start, pat)) = self.next_leftmost_longest(bytes, cursor) {
                if match_start > cursor {
                    let prefix = &input[cursor..match_start];
                    out.push_str(prefix);
                    out_utf16 = out_utf16.saturating_add(utf8_to_utf16_len(prefix));
                }
                offsets.record_replacement(out_utf16, pat.key_utf16_len, pat.value_utf16_len);
                out.push_str(&pat.value);
                out_utf16 = out_utf16.saturating_add(pat.value_utf16_len);
                cursor = match_start + pat.key_utf8_len;
            } else {
                let tail = &input[cursor..];
                out.push_str(tail);
                break;
            }
        }
    }
}

// ============================================================================
// PatternReplaceCharFilter
// ============================================================================

/// Patterns with look-ahead, look-behind or back references need the backtracking engine.
#[derive(Debug, Clone)]
enum Pattern {
    Plain(Regex),
    Backtracking(fancy_regex::Regex),
}

impl Pattern {
    /// `pattern` with `flags` (the letters of `(?imsx)`) in front, after the plain engine
    /// refused it.
    fn backtracking(pattern: &str, flags: &str) -> Option<Self> {
        let pattern = if flags.is_empty() {
            pattern.to_owned()
        } else {
            format!("(?{flags}){pattern}")
        };
        fancy_regex::Regex::new(&pattern)
            .ok()
            .map(Self::Backtracking)
    }
}

/// Built-in OpenSearch `pattern_replace` character filter using `regex::Regex`.
///
/// Replaces every non-overlapping match of `pattern` with `replacement` (supporting `$1`, `$2`,
/// `${name}` capture group expansion) and records exact cumulative UTF-16 offset corrections.
#[derive(Debug, Clone)]
pub struct PatternReplaceCharFilter {
    regex: Pattern,
    replacement: String,
    pattern: String,
    modern: bool,
}

impl PatternReplaceCharFilter {
    /// Compiles `pattern` into a [`PatternReplaceCharFilter`] with the given `replacement`.
    pub fn new(pattern: &str, replacement: &str) -> QuorixResult<Self> {
        let rewritten = crate::extra_tokenizers::rewrite_java_ascii_shorthands(pattern);
        let regex = Regex::new(&rewritten)
            .map(Pattern::Plain)
            .or_else(|err| Pattern::backtracking(&rewritten, "").ok_or(err))
            .map_err(|err| QuorixError::IllegalArgument {
                reason: format!("invalid pattern_replace regex [{pattern}]: {err}"),
            })?;
        Ok(Self {
            regex,
            replacement: replacement.to_owned(),
            pattern: pattern.to_owned(),
            modern: true,
        })
    }

    /// Compiles `pattern` with optional Java-style regex flags (supports `CASE_INSENSITIVE`,
    /// `MULTILINE`, `DOTALL`, `UNICODE_CASE`, `COMMENTS`).
    pub fn with_flags(pattern: &str, replacement: &str, flags: Option<&str>) -> QuorixResult<Self> {
        Self::with_flags_version(pattern, replacement, flags, crate::CURRENT_ANALYSIS_VERSION)
    }

    /// Compiles `pattern` with flags for the given index analysis version.
    pub fn with_flags_version(
        pattern: &str,
        replacement: &str,
        flags: Option<&str>,
        version: u32,
    ) -> QuorixResult<Self> {
        let modern = version >= crate::CURRENT_ANALYSIS_VERSION;
        let rewritten = crate::extra_tokenizers::rewrite_java_ascii_shorthands(pattern);
        let mut builder = RegexBuilder::new(&rewritten);
        let mut has_case_insensitive = false;
        let mut has_unicode_case = false;
        if let Some(raw_flags) = flags {
            for flag in raw_flags
                .split('|')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                match flag {
                    "CASE_INSENSITIVE" => {
                        has_case_insensitive = true;
                        builder.case_insensitive(true);
                    }
                    "MULTILINE" => {
                        builder.multi_line(true);
                    }
                    "DOTALL" => {
                        builder.dot_matches_new_line(true);
                    }
                    "UNICODE_CASE" => {
                        has_unicode_case = true;
                        builder.unicode(true);
                    }
                    "COMMENTS" => {
                        builder.ignore_whitespace(true);
                    }
                    other => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("unsupported regex flag [{other}]"),
                        });
                    }
                }
            }
        }
        // Java `Pattern.CASE_INSENSITIVE` folds ASCII only unless `UNICODE_CASE` is also set.
        if modern && has_case_insensitive && !has_unicode_case {
            builder.unicode(false);
        }
        let letters: String = flags
            .into_iter()
            .flat_map(|raw| raw.split('|'))
            .filter_map(|flag| match flag.trim() {
                "CASE_INSENSITIVE" => Some('i'),
                "MULTILINE" => Some('m'),
                "DOTALL" => Some('s'),
                "COMMENTS" => Some('x'),
                _ => None,
            })
            .collect();
        let regex = builder
            .build()
            .map(Pattern::Plain)
            .or_else(|err| Pattern::backtracking(&rewritten, &letters).ok_or(err))
            .map_err(|err| QuorixError::IllegalArgument {
                reason: format!("invalid pattern_replace regex [{pattern}]: {err}"),
            })?;
        Ok(Self {
            regex,
            replacement: replacement.to_owned(),
            pattern: pattern.to_owned(),
            modern,
        })
    }

    /// Returns the source regex pattern string.
    #[must_use]
    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    /// Returns the replacement template string.
    #[must_use]
    pub fn replacement(&self) -> &str {
        &self.replacement
    }
}

impl CharFilter for PatternReplaceCharFilter {
    fn apply(&self, input: &str, out: &mut String, offsets: &mut OffsetCorrector) {
        let mut cursor = 0usize;
        let mut out_utf16 = 0u32;
        let mut expanded = String::new();

        let mut replace = |m: std::ops::Range<usize>, expand: &dyn Fn(&mut String)| {
            if m.start > cursor {
                let prefix = &input[cursor..m.start];
                out.push_str(prefix);
                out_utf16 = out_utf16.saturating_add(utf8_to_utf16_len(prefix));
            }
            expanded.clear();
            expand(&mut expanded);
            let orig_utf16 = utf8_to_utf16_len(&input[m.clone()]);
            let repl_utf16 = utf8_to_utf16_len(&expanded);
            offsets.record_replacement(out_utf16, orig_utf16, repl_utf16);
            out.push_str(&expanded);
            out_utf16 = out_utf16.saturating_add(repl_utf16);
            cursor = m.end;
        };
        match &self.regex {
            Pattern::Plain(regex) => {
                for caps in regex.captures_iter(input) {
                    if let Some(m) = caps.get(0) {
                        if self.modern {
                            replace(m.range(), &|to| {
                                expand_plain_replacement(&caps, &self.replacement, to);
                            });
                        } else {
                            replace(m.range(), &|to| caps.expand(&self.replacement, to));
                        }
                    }
                }
            }
            // A match that runs into the backtracking limit ends the replacing.
            Pattern::Backtracking(regex) => {
                for caps in regex.captures_iter(input).map_while(Result::ok) {
                    if let Some(m) = caps.get(0) {
                        replace(m.range(), &|to| {
                            expand_fancy_replacement(&caps, &self.replacement, to);
                        });
                    }
                }
            }
        }

        if cursor < input.len() {
            out.push_str(&input[cursor..]);
        }
    }
}

/// Expands `$0`, `$1`, `${name}`, and `$$` for `regex::Captures` using Java `Matcher` rules.
fn expand_plain_replacement(caps: &regex::Captures<'_>, replacement: &str, out: &mut String) {
    expand_java_replacement(
        replacement,
        out,
        |idx| caps.get(idx).map(|m| m.as_str()),
        |name| caps.name(name).map(|m| m.as_str()),
    );
}

/// Expands `$0`, `$1`, `${name}`, and `$$` for `fancy_regex::Captures` using Java `Matcher`
/// rules, where numeric group references stop at the first non-digit (`$1_` -> group 1 + `_`).
fn expand_fancy_replacement(
    caps: &fancy_regex::Captures<'_, str>,
    replacement: &str,
    out: &mut String,
) {
    expand_java_replacement(
        replacement,
        out,
        |idx| caps.get(idx).map(|m| m.as_str()),
        |name| caps.name(name).map(|m| m.as_str()),
    );
}

fn expand_java_replacement<'a>(
    replacement: &str,
    out: &mut String,
    get_idx: impl Fn(usize) -> Option<&'a str>,
    get_name: impl Fn(&str) -> Option<&'a str>,
) {
    let bytes = replacement.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'$' {
            let next = replacement[i..]
                .find('$')
                .map_or(bytes.len(), |off| i + off);
            out.push_str(&replacement[i..next]);
            i = next;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            out.push('$');
            break;
        }
        match bytes[i] {
            b'$' => {
                out.push('$');
                i += 1;
            }
            b'{' => {
                if let Some(rel) = replacement[i + 1..].find('}') {
                    let name = &replacement[i + 1..i + 1 + rel];
                    let matched = name
                        .parse::<usize>()
                        .ok()
                        .and_then(&get_idx)
                        .or_else(|| get_name(name));
                    if let Some(m) = matched {
                        out.push_str(m);
                    }
                    i += rel + 2;
                } else {
                    out.push('$');
                }
            }
            b'0'..=b'9' => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if let Ok(idx) = replacement[start..i].parse::<usize>()
                    && let Some(m) = get_idx(idx)
                {
                    out.push_str(m);
                }
            }
            _ => {
                out.push('$');
            }
        }
    }
}

/// Resolves the backslash escapes allowed in mapping rules (`\\n`, `\\t`, `\\uXXXX`, ...),
/// failing with OpenSearch's `runtime_exception` on invalid `\u` sequences.
pub(crate) fn try_unescape_rule(text: &str, line_no: usize) -> QuorixResult<String> {
    if !text.contains('\\') {
        return Ok(text.to_owned());
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('b') => out.push('\u{8}'),
            Some('f') => out.push('\u{c}'),
            Some('u') => {
                let hex: String = chars.clone().take(4).collect();
                if hex.len() != 4 {
                    return Err(QuorixError::Typed {
                        status: 500,
                        error_type: "runtime_exception".to_owned(),
                        reason: format!("Line [{line_no}]: Invalid unicode escape : [\\u{hex}]"),
                        caused_by: None,
                    });
                }
                match u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                    Some(ch) => {
                        out.push(ch);
                        for _ in 0..4 {
                            chars.next();
                        }
                    }
                    None => {
                        return Err(QuorixError::Typed {
                            status: 500,
                            error_type: "runtime_exception".to_owned(),
                            reason: format!(
                                "Line [{line_no}]: For input string: \"{hex}\" under radix 16"
                            ),
                            caused_by: None,
                        });
                    }
                }
            }
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    Ok(out)
}

/// Resolves the backslash escapes allowed in mapping rules (`\\n`, `\\t`, `\\uXXXX`, ...).
pub(crate) fn unescape_rule(text: &str) -> String {
    if !text.contains('\\') {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('b') => out.push('\u{8}'),
            Some('f') => out.push('\u{c}'),
            Some('u') => {
                let hex: String = chars.clone().take(4).collect();
                match u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                    Some(ch) if hex.len() == 4 => {
                        out.push(ch);
                        for _ in 0..4 {
                            chars.next();
                        }
                    }
                    _ => out.push('u'),
                }
            }
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_rules_skip_comments_and_report_the_line() {
        assert!(MappingCharFilter::from_rules(["# note", "a => b"]).is_ok());
        let err = MappingCharFilter::from_rules(["a => b", "  # note"]).unwrap_err();
        assert!(err.to_string().contains("Line [2]: Invalid mapping rule"));
    }

    #[test]
    fn html_strip_strips_tags_scripts_comments_and_decodes_entities() {
        let filter = HtmlStripCharFilter::with_escaped_tags(["em"]);
        let input =
            "<!--hi--><script>bad()</script><p><b>Hello</b> &amp; <em>world</em> &#x1F600;</p>";
        let mut out = String::new();
        let mut corr = OffsetCorrector::new();
        filter.apply(input, &mut out, &mut corr);
        assert_eq!(out, "\n\nHello & <em>world</em> 😀\n");

        // Verify exact UTF-16 offset mapping for "Hello" and "😀".
        let hello_out = out.find("Hello").unwrap();
        let hello_orig = input.find("Hello").unwrap();
        assert_eq!(
            filter.correct_offset(utf8_to_utf16_len(&out[..hello_out]), &corr),
            utf8_to_utf16_len(&input[..hello_orig])
        );
        let emoji_out = out.find("😀").unwrap();
        let emoji_orig = input.find("&#x1F600;").unwrap();
        assert_eq!(
            filter.correct_offset(utf8_to_utf16_len(&out[..emoji_out]), &corr),
            utf8_to_utf16_len(&input[..emoji_orig])
        );
    }

    #[test]
    fn mapping_aho_corasick_longest_leftmost() {
        let filter = MappingCharFilter::from_rules(["a => X", "ab => Y", "abc => Z", "ph => f"])
            .expect("valid rules");
        let input = "abc ab a phone";
        let mut out = String::new();
        let mut corr = OffsetCorrector::new();
        filter.apply(input, &mut out, &mut corr);
        assert_eq!(out, "Z Y X fone");

        let one_out = out.find("one").unwrap();
        let one_orig = input.find("one").unwrap();
        assert_eq!(
            filter.correct_offset(utf8_to_utf16_len(&out[..one_out]), &corr),
            utf8_to_utf16_len(&input[..one_orig])
        );
    }

    #[test]
    fn pattern_replace_captures_and_offsets() {
        let filter = PatternReplaceCharFilter::new(r"(\d+)-(\d+)", "${1}_${2}").unwrap();
        let input = "id: 12-345 done";
        let mut out = String::new();
        let mut corr = OffsetCorrector::new();
        filter.apply(input, &mut out, &mut corr);
        assert_eq!(out, "id: 12_345 done");

        let done_out = out.find("done").unwrap();
        let done_orig = input.find("done").unwrap();
        assert_eq!(
            filter.correct_offset(utf8_to_utf16_len(&out[..done_out]), &corr),
            utf8_to_utf16_len(&input[..done_orig])
        );
    }

    #[test]
    fn pattern_replace_lookahead_and_invalid_mapping_rule() {
        let filter = PatternReplaceCharFilter::new(r"(\d+)-(?=\d)", "$1_").unwrap();
        let mut out = String::new();
        let mut corr = OffsetCorrector::new();
        filter.apply("123-456-789 -x", &mut out, &mut corr);
        assert_eq!(out, "123_456_789 -x");

        let err = MappingCharFilter::from_rules(["a"]).unwrap_err();
        match err {
            QuorixError::Typed {
                status: 500,
                error_type,
                ..
            } => assert_eq!(error_type, "runtime_exception"),
            other => panic!("unexpected error: {other:?}"),
        }
    }
}
