//! Safe HTML/tag rendering for highlighted passages with overlap coalescing and FVH tag cycling.

use super::config::{DEFAULT_POST_TAG, DEFAULT_PRE_TAG, HighlightType};
use super::extract::HighlightSpan;
use super::utf16::{snap_byte_ceil, snap_byte_floor};

/// Merged non-overlapping span in UTF-8 byte coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RenderSpan {
    start_byte: usize,
    end_byte: usize,
    term_id: usize,
}

/// Renders `text[passage_start..passage_end]` wrapping every overlapping match span in tags.
///
/// For [`HighlightType::Fvh`], tags cycle per distinct `term_id` across `pre_tags`/`post_tags`.
/// For [`HighlightType::Unified`] and [`HighlightType::Plain`], `pre_tags[0]`/`post_tags[0]`
/// are used consistently.
#[must_use]
pub fn render_passage(
    text: &str,
    passage_start: usize,
    passage_end: usize,
    spans: &[HighlightSpan],
    highlight_type: HighlightType,
    pre_tags: &[String],
    post_tags: &[String],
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
                term_id: s.term_id,
            });
        }
    }

    if local.is_empty() {
        return text[p_start..p_end].to_owned();
    }

    local.sort_by_key(|s| (s.start_byte, s.end_byte, s.term_id));

    // Coalesce overlapping / adjacent identical spans so tags never interleave.
    let mut merged: Vec<RenderSpan> = Vec::with_capacity(local.len());
    for cur in local {
        if let Some(last) = merged.last_mut()
            && cur.start_byte < last.end_byte
        {
            last.end_byte = last.end_byte.max(cur.end_byte);
            last.term_id = last.term_id.min(cur.term_id);
        } else {
            merged.push(cur);
        }
    }

    let mut out = String::with_capacity((p_end - p_start) + merged.len() * 12);
    let mut cursor = p_start;
    for span in merged {
        out.push_str(&text[cursor..span.start_byte]);
        let (pre, post) = select_tags(highlight_type, span.term_id, pre_tags, post_tags);
        out.push_str(pre);
        out.push_str(&text[span.start_byte..span.end_byte]);
        out.push_str(post);
        cursor = span.end_byte;
    }
    out.push_str(&text[cursor..p_end]);
    out
}

fn select_tags<'a>(
    highlight_type: HighlightType,
    term_id: usize,
    pre_tags: &'a [String],
    post_tags: &'a [String],
) -> (&'a str, &'a str) {
    let idx = match highlight_type {
        HighlightType::Fvh => term_id,
        HighlightType::Unified | HighlightType::Plain => 0,
    };
    let pre = if pre_tags.is_empty() {
        DEFAULT_PRE_TAG
    } else {
        pre_tags[idx % pre_tags.len()].as_str()
    };
    let post = if post_tags.is_empty() {
        DEFAULT_POST_TAG
    } else {
        post_tags[idx % post_tags.len()].as_str()
    };
    (pre, post)
}
