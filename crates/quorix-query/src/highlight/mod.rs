//! OpenSearch 3.10.1 Highlighters: `unified`, `fvh`, and `plain`.
//!
//! - Uses `.qseg` Section 3 (`POSITIONS_OFFSETS`) UTF-16 offsets when available, automatically
//!   falling back to on-the-fly re-analysis via `quorix-analysis`.
//! - Uses `icu_segmenter::SentenceSegmenter` (`sentence` default), `WordSegmenter` (`word`), or
//!   safe char boundaries (`chars`).
//! - Strictly enforces UTF-16/UTF-8 boundary safety (never splits multi-byte UTF-8 or surrogate pairs).
//! - Fail-closed `SecurityContext` FLS/masking gate before highlighting any field.
//! - Zero `unsafe`, zero JSON DOM allocations (`sonic_rs::Value` / `serde_json::Value`).

pub mod config;
pub mod extract;
mod plain;
pub mod render;
pub mod scoring;
mod unified;
pub mod utf16;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;

use crate::dsl::Query;

pub use config::{
    BoundaryScanner, DEFAULT_FRAGMENT_SIZE, DEFAULT_NO_MATCH_SIZE, DEFAULT_NUMBER_OF_FRAGMENTS,
    DEFAULT_POST_TAG, DEFAULT_PRE_TAG, Fragmenter, HighlightFieldConfig, HighlightOrder,
    HighlightRequest, HighlightResult, HighlightType, ResolvedHighlightConfig, STYLED_POST_TAGS,
    STYLED_PRE_TAGS, parse_highlight_request, parse_highlight_request_bytes,
};
pub use extract::{
    ExtractedQueryTerms, HighlightSpan, extract_query_terms, extract_spans_by_reanalysis,
    extract_spans_from_positions_offsets,
};
pub use render::render_passage;
pub use scoring::{
    PASSAGE_BM25_B, PASSAGE_BM25_K1, PASSAGE_BM25_PIVOT, ScoredPassage, compute_boundaries,
    score_passage, select_passages,
};
pub use utf16::{
    byte_to_utf16_offset, snap_byte_ceil, snap_byte_floor, truncate_utf16_safe, utf16_len,
    utf16_offset_to_byte_ceil, utf16_offset_to_byte_floor, utf16_span_to_byte_range,
};

/// Execution context shared across highlighting a document's fields.
pub struct HighlightContext<'a> {
    /// Analyzer registry used for query analysis and on-the-fly fallback re-analysis.
    pub analyzer_registry: &'a AnalyzerRegistry,
    /// Security context enforcing fail-closed FLS and field-masking gates.
    pub sec: &'a SecurityContext,
    /// Optional immutable segment reader providing Section 3 (`POSITIONS_OFFSETS`) fast path.
    pub segment: Option<&'a dyn SegmentReader>,
    /// Optional segment-local document ID corresponding to `segment`.
    pub doc_id: Option<u32>,
    /// Default field analyzer name (defaults to `"standard"`).
    pub default_analyzer: &'a str,
    /// Mapping-level check that a field is mapped with `term_vector` offsets; consulted by `fvh`
    /// when no segment reader is available.
    pub offset_term_vectors: Option<&'a dyn Fn(&str) -> bool>,
    /// Analyzers a field is mapped with: `(index analyzer, search analyzer)`.
    #[allow(clippy::type_complexity)]
    pub field_analyzer: Option<&'a dyn Fn(&str) -> Option<(String, Option<String>)>>,
}

impl<'a> HighlightContext<'a> {
    /// Creates a re-analysis-only [`HighlightContext`] without a segment reader.
    #[must_use]
    pub const fn without_segment(
        analyzer_registry: &'a AnalyzerRegistry,
        sec: &'a SecurityContext,
    ) -> Self {
        Self {
            analyzer_registry,
            sec,
            segment: None,
            doc_id: None,
            default_analyzer: "standard",
            offset_term_vectors: None,
            field_analyzer: None,
        }
    }

    /// Creates a [`HighlightContext`] backed by a [`SegmentReader`] for the `POSITIONS_OFFSETS`
    /// fast path (with automatic re-analysis fallback).
    #[must_use]
    pub const fn with_segment(
        analyzer_registry: &'a AnalyzerRegistry,
        sec: &'a SecurityContext,
        segment: &'a dyn SegmentReader,
        doc_id: u32,
    ) -> Self {
        Self {
            analyzer_registry,
            sec,
            segment: Some(segment),
            doc_id: Some(doc_id),
            default_analyzer: "standard",
            offset_term_vectors: None,
            field_analyzer: None,
        }
    }
}

/// Highlights a single field value of a document against `query` and `request`.
///
/// Enforces fail-closed `SecurityContext` FLS and masking checks before inspecting offsets or
/// text: denied or masked fields always return an empty `Vec<String>`.
pub fn highlight_field(
    field: &str,
    text: &str,
    query: &Query,
    request: &HighlightRequest,
    ctx: &HighlightContext<'_>,
) -> QuorixResult<Vec<String>> {
    // Fail-closed FLS & masking gate: never highlight or return snippets from restricted fields.
    if !ctx.sec.can_access_field_unmasked(field) {
        return Ok(Vec::new());
    }

    if text.is_empty() {
        return Ok(Vec::new());
    }

    let cfg = request.resolve_for_field(field);

    // OpenSearch 3.10.1 parity: `fvh` requires the target field to be indexed with
    // `with_positions_offsets` term vectors.
    if cfg.highlight_type == HighlightType::Fvh {
        let has_term_vectors_with_offsets = match (ctx.segment, ctx.doc_id) {
            (Some(seg), Some(_)) => seg
                .field_id_by_name(field, ctx.sec)
                .and_then(|fid| seg.positions_offsets(fid, ctx.sec))
                .is_some(),
            _ => ctx.offset_term_vectors.is_some_and(|check| check(field)),
        };
        if !has_term_vectors_with_offsets {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "the field [{field}] should be indexed with term vector with position offsets to be used with fast vector highlighter"
                ),
            });
        }
    }

    let effective_query = cfg.highlight_query.unwrap_or(query);
    let mapped = ctx.field_analyzer.and_then(|lookup| lookup(field));
    let (index_analyzer, search_analyzer) = match &mapped {
        Some((index, search)) => (index.as_str(), search.as_deref().unwrap_or(index.as_str())),
        None => (ctx.default_analyzer, ctx.default_analyzer),
    };
    let analyzer_name = cfg.analyzer.unwrap_or(index_analyzer);
    let query_analyzer = cfg.analyzer.unwrap_or(search_analyzer);

    let extracted = extract_query_terms(
        effective_query,
        field,
        cfg.require_field_match,
        ctx.analyzer_registry,
        query_analyzer,
    );

    if extracted.is_empty() {
        return Ok(no_match_fallback(
            text,
            &cfg,
            ctx.analyzer_registry,
            analyzer_name,
        ));
    }

    // `plain` breaks and marks the text the way Lucene's plain highlighter does.
    if cfg.highlight_type == HighlightType::Plain {
        let fragments =
            plain::plain_fragments(text, &extracted, ctx.analyzer_registry, analyzer_name, &cfg);
        return Ok(if fragments.is_empty() {
            no_match_fallback(text, &cfg, ctx.analyzer_registry, analyzer_name)
        } else {
            fragments
        });
    }

    // Offset extraction:
    // - `Plain` always re-analyzes on the fly (OpenSearch parity).
    // - `Unified` & `Fvh` attempt Section 3 (`POSITIONS_OFFSETS`) first, then fall back cleanly.
    let mut spans = match (cfg.highlight_type, ctx.segment, ctx.doc_id) {
        (HighlightType::Unified | HighlightType::Fvh, Some(seg), Some(doc_id)) => {
            if let Some(pos_spans) =
                extract_spans_from_positions_offsets(seg, doc_id, field, text, &extracted, ctx.sec)?
            {
                pos_spans
            } else {
                extract_spans_by_reanalysis(text, &extracted, ctx.analyzer_registry, analyzer_name)
            }
        }
        _ => extract_spans_by_reanalysis(text, &extracted, ctx.analyzer_registry, analyzer_name),
    };

    plain::retain_phrase_matches(
        text,
        &extracted,
        ctx.analyzer_registry,
        analyzer_name,
        &mut spans,
    );
    if spans.is_empty() {
        return Ok(no_match_fallback(
            text,
            &cfg,
            ctx.analyzer_registry,
            analyzer_name,
        ));
    }

    let passages = select_passages(
        text,
        &spans,
        cfg.highlight_type,
        cfg.boundary_scanner,
        cfg.fragment_size,
        cfg.number_of_fragments,
        cfg.order,
    );

    let mut out = Vec::with_capacity(passages.len());
    for p in passages {
        out.push(render_passage(
            text,
            p.start_byte,
            p.end_byte,
            &spans,
            cfg.highlight_type,
            cfg.pre_tags,
            cfg.post_tags,
        ));
    }
    Ok(out)
}

/// Highlights all fields listed in `request.fields` using the provided `field_values` lookup.
///
/// Fields denied by FLS or covered by a masking rule are silently omitted (fail-closed).
pub fn highlight_document<'a>(
    field_values: impl Fn(&str) -> Option<&'a str>,
    query: &Query,
    request: &HighlightRequest,
    ctx: &HighlightContext<'_>,
) -> QuorixResult<HighlightResult> {
    highlight_document_values(
        |field| field_values(field).map(|text| vec![text]),
        query,
        request,
        ctx,
    )
}

/// Like [`highlight_document`] for fields that hold several values: each value is highlighted
/// on its own and the fragments follow the order of the values, up to `number_of_fragments`.
pub fn highlight_document_values<'a>(
    field_values: impl Fn(&str) -> Option<Vec<&'a str>>,
    query: &Query,
    request: &HighlightRequest,
    ctx: &HighlightContext<'_>,
) -> QuorixResult<HighlightResult> {
    let mut result = HighlightResult::new();
    for field in request.fields.keys() {
        if !ctx.sec.can_access_field_unmasked(field) {
            continue;
        }
        let Some(values) = field_values(field) else {
            continue;
        };
        let frags = if let [text] = values.as_slice() {
            highlight_field(field, text, query, request, ctx)?
        } else {
            // Stored offsets span the joined values, so re-analyze each value alone.
            let single = HighlightContext {
                analyzer_registry: ctx.analyzer_registry,
                sec: ctx.sec,
                segment: None,
                doc_id: None,
                default_analyzer: ctx.default_analyzer,
                offset_term_vectors: ctx.offset_term_vectors,
                field_analyzer: ctx.field_analyzer,
            };
            let resolved = request.resolve_for_field(field);
            if resolved.highlight_type == HighlightType::Unified && resolved.number_of_fragments > 0
            {
                // The unified highlighter sees all values as one text, split by paragraph marks.
                let joined = values.join("\u{2029}");
                highlight_field(field, &joined, query, request, &single)?
                    .into_iter()
                    .map(|f| f.trim_matches('\u{2029}').to_owned())
                    .filter(|f| !f.is_empty())
                    .collect()
            } else {
                let limit = resolved.number_of_fragments;
                let mut all = Vec::new();
                for text in values {
                    all.extend(highlight_field(field, text, query, request, &single)?);
                    if limit > 0 && all.len() >= limit {
                        all.truncate(limit);
                        break;
                    }
                }
                all
            }
        };
        result.insert(field.clone(), frags);
    }
    Ok(result)
}

/// The excerpt returned when nothing matches: the plain highlighter ends it at the last token
/// that ends before `no_match_size`, the unified one at the first word break after it.
fn no_match_fallback(
    text: &str,
    cfg: &ResolvedHighlightConfig<'_>,
    registry: &AnalyzerRegistry,
    analyzer_name: &str,
) -> Vec<String> {
    let size = cfg.no_match_size;
    if size == 0 {
        return Vec::new();
    }
    let end = match cfg.highlight_type {
        HighlightType::Plain => {
            let mut end = 0_usize;
            for (_, _, _, end_u16) in extract::analyze_to_tokens(registry, analyzer_name, text) {
                let end_u16 = end_u16 as usize;
                if end_u16 >= size {
                    if end_u16 == size {
                        end = size;
                    }
                    break;
                }
                end = end_u16;
            }
            utf16_offset_to_byte_floor(text, u32::try_from(end).unwrap_or(u32::MAX))
        }
        HighlightType::Unified => {
            if utf16_len(text) as usize <= size {
                text.len()
            } else {
                let words = compute_boundaries(text, BoundaryScanner::Word);
                words
                    .into_iter()
                    .find(|&b| byte_to_utf16_offset(text, b) as usize > size)
                    .unwrap_or(text.len())
            }
        }
        HighlightType::Fvh => text.len().min(truncate_utf16_safe(text, size).len()),
    };
    let slice = if cfg.highlight_type == HighlightType::Unified {
        text[..end].trim_end()
    } else {
        &text[..end]
    };
    if slice.is_empty() {
        Vec::new()
    } else {
        vec![slice.to_owned()]
    }
}
