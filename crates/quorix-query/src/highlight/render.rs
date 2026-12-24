//! Safe HTML/tag rendering for highlighted passages with overlap coalescing.

use super::config::{DEFAULT_POST_TAG, DEFAULT_PRE_TAG};
use super::extract::HighlightSpan;
use super::utf16::{snap_byte_ceil, snap_byte_floor};

/// Merged non-overlapping span in UTF-8 byte coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RenderSpan {
    start_byte: usize,
    end_byte: usize,
}

/// Renders `text[passage_start..passage_end]` wrapping every overlapping match span in tags.
///
/// The first tag of `pre_tags` and `post_tags` is used; `html` escapes the text.
#[must_use]
pub fn render_passage(
    text: &str,
    passage_start: usize,
    passage_end: usize,
    spans: &[HighlightSpan],
    pre_tags: &[String],
    post_tags: &[String],
    html: bool,
) -> String {
    let p_start = snap_byte_floor(text, passage_start);
    let p_end = snap_byte_ceil(text, passage_end).max(p_start);
    if p_start >= p_end {
        return String::new();
    }

    let mut local: Vec<RenderSpan> = Vec::new();
    for s in spans {
        if s.end_byte <= p_start || s.start_byte >= p_end {
            continue;
        }
        let start = snap_byte_floor(text, s.start_byte.max(p_start));
        let end = snap_byte_ceil(text, s.end_byte.min(p_end));
        if start < end {
            local.push(RenderSpan {
                start_byte: start,
                end_byte: end,
            });
        }
    }

    if local.is_empty() {
        return encode_text(&text[p_start..p_end], html).into_owned();
    }

    local.sort_by_key(|s| (s.start_byte, s.end_byte));

    // Coalesce overlapping / adjacent identical spans so tags never interleave.
    let mut merged: Vec<RenderSpan> = Vec::with_capacity(local.len());
    for cur in local {
        if let Some(last) = merged.last_mut()
            && cur.start_byte < last.end_byte
        {
            last.end_byte = last.end_byte.max(cur.end_byte);
        } else {
            merged.push(cur);
        }
    }

    let pre = pre_tags.first().map_or(DEFAULT_PRE_TAG, String::as_str);
    let post = post_tags.first().map_or(DEFAULT_POST_TAG, String::as_str);
    let mut out = String::with_capacity((p_end - p_start) + merged.len() * 12);
    let mut cursor = p_start;
    for span in merged {
        out.push_str(&encode_text(&text[cursor..span.start_byte], html));
        out.push_str(pre);
        out.push_str(&encode_text(&text[span.start_byte..span.end_byte], html));
        out.push_str(post);
        cursor = span.end_byte;
    }
    out.push_str(&encode_text(&text[cursor..p_end], html));
    out
}

/// `text` as it goes into a fragment: escaped when the encoder is `html`.
pub(super) fn encode_text(text: &str, html: bool) -> std::borrow::Cow<'_, str> {
    if !html || !text.contains(['"', '&', '<', '>', '\'', '/']) {
        return text.into();
    }
    let mut out = String::with_capacity(text.len() + 16);
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("&quot;"),
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\'' => out.push_str("&#x27;"),
            '/' => out.push_str("&#x2F;"),
            other => out.push(other),
        }
    }
    out.into()
}
