//! OpenSearch 3.10.1 Highlighters: `unified`, `fvh`, and `plain`.
//!
//! - Uses `.qseg` Section 3 (`POSITIONS_OFFSETS`) UTF-16 offsets when available, automatically
//!   falling back to on-the-fly re-analysis via `quorix-analysis`.
//! - Uses ICU4J 2.4 `BreakIteratorRules` / `RuleBasedBreakIterator` for `sentence` (default) and
//!   `word`, or safe char boundaries (`chars`).
//! - Strictly enforces UTF-16/UTF-8 boundary safety (never splits multi-byte UTF-8 or surrogate pairs).
//! - Fail-closed `SecurityContext` FLS/masking gate before highlighting any field.
//! - Zero `unsafe`, zero JSON DOM allocations (`sonic_rs::Value` / `serde_json::Value`).

mod break_rules;
pub mod config;
pub mod extract;
mod fvh;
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
    DEFAULT_POST_TAG, DEFAULT_PRE_TAG, Fragmenter, FvhOptions, HighlightFieldConfig,
    HighlightOrder, HighlightRequest, HighlightResult, HighlightType, ResolvedHighlightConfig,
    STYLED_POST_TAGS, STYLED_PRE_TAGS, SemanticHighlightOptions, SemanticModelId,
    parse_highlight_request, parse_highlight_request_bytes,
};
pub use extract::{
    ExtractedQueryTerms, HighlightSpan, extract_query_terms, extract_spans_by_reanalysis,
    extract_spans_from_positions_offsets, sayt_root_analyzer, shingle_analyzer,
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
    /// Fields a query is not analyzed with positions for: a phrase on them marks its words
    /// wherever they occur.
    pub phrases_as_terms: Option<&'a dyn Fn(&str) -> bool>,
    /// Fields whose offsets the index stores, so that the analysis limit does not apply.
    pub stored_offsets: Option<&'a dyn Fn(&str) -> bool>,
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
            phrases_as_terms: None,
            stored_offsets: None,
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
            phrases_as_terms: None,
            stored_offsets: None,
        }
    }
}

/// Query terms and analyzer names prepared once per `(index, field)` and reused across hits.
pub struct PreparedHighlightField {
    index_analyzer: String,
    extracted: ExtractedQueryTerms,
    matched: Vec<(String, String, ExtractedQueryTerms)>,
}

/// Extracts query terms and `matched_fields` rules for `field` so they can be reused across hits.
#[must_use]
#[allow(clippy::type_complexity)]
pub fn prepare_highlight_field(
    field: &str,
    query: &Query,
    cfg: &ResolvedHighlightConfig<'_>,
    registry: &AnalyzerRegistry,
    default_analyzer: &str,
    field_analyzer: Option<&dyn Fn(&str) -> Option<(String, Option<String>)>>,
    phrases_as_terms: Option<&dyn Fn(&str) -> bool>,
) -> PreparedHighlightField {
    let effective_query = cfg.highlight_query.unwrap_or(query);
    let mapped = field_analyzer.and_then(|lookup| lookup(field));
    let (index_analyzer, search_analyzer) = match &mapped {
        Some((index, search)) => (index.as_str(), search.as_deref().unwrap_or(index.as_str())),
        None => (default_analyzer, default_analyzer),
    };
    let analyzer_name = cfg.analyzer.unwrap_or(index_analyzer);
    let query_analyzer = cfg.analyzer.unwrap_or(search_analyzer);

    let mut extracted = extract_query_terms(
        effective_query,
        field,
        cfg.require_field_match,
        registry,
        query_analyzer,
    );
    if phrases_as_terms.is_some_and(|check| check(field)) {
        extracted.flatten_phrases();
    }

    // The unified highlighter also marks what the queries of `matched_fields` match, read
    // with the analyzer of each of those fields.
    let matched: Vec<(String, String, ExtractedQueryTerms)> = match cfg.matched_fields {
        Some(names) if cfg.highlight_type == HighlightType::Unified && cfg.require_field_match => {
            let mut seen = std::collections::BTreeSet::new();
            names
                .iter()
                .filter(|name| name.as_str() != field && seen.insert(name.as_str()))
                .map(|name| {
                    let mapped = field_analyzer.and_then(|lookup| lookup(name));
                    let (index, search) = match &mapped {
                        Some((index, search)) => {
                            (index.as_str(), search.as_deref().unwrap_or(index.as_str()))
                        }
                        None => (default_analyzer, default_analyzer),
                    };
                    let mut terms =
                        extract_query_terms(effective_query, name, true, registry, search);
                    if phrases_as_terms.is_some_and(|check| check(name)) {
                        terms.flatten_phrases();
                    }
                    (name.clone(), index.to_owned(), terms)
                })
                .collect()
        }
        _ => Vec::new(),
    };

    PreparedHighlightField {
        index_analyzer: analyzer_name.to_owned(),
        extracted,
        matched,
    }
}

/// Highlights a single field value using pre-extracted [`PreparedHighlightField`] state.
pub fn highlight_field_prepared(
    field: &str,
    text: &str,
    cfg: &ResolvedHighlightConfig<'_>,
    prepared: &PreparedHighlightField,
    ctx: &HighlightContext<'_>,
) -> QuorixResult<Vec<String>> {
    highlight_field_prepared_inner(field, text, cfg, prepared, ctx, false)
}

/// Highlights multi-value text joined with `\u{2029}` while keeping each value as a separate
/// passage boundary.
pub fn highlight_field_prepared_joined(
    field: &str,
    text: &str,
    cfg: &ResolvedHighlightConfig<'_>,
    prepared: &PreparedHighlightField,
    ctx: &HighlightContext<'_>,
) -> QuorixResult<Vec<String>> {
    highlight_field_prepared_inner(field, text, cfg, prepared, ctx, true)
}

fn highlight_field_prepared_inner(
    field: &str,
    text: &str,
    cfg: &ResolvedHighlightConfig<'_>,
    prepared: &PreparedHighlightField,
    ctx: &HighlightContext<'_>,
    split_para_sep: bool,
) -> QuorixResult<Vec<String>> {
    // Fail-closed FLS & masking gate: never highlight or return snippets from restricted fields.
    if !ctx.sec.can_access_field_unmasked(field) {
        return Ok(Vec::new());
    }
    if cfg.highlight_type == HighlightType::Unified
        && cfg.boundary_scanner == BoundaryScanner::Chars
        && cfg.number_of_fragments != 0
    {
        return Err(QuorixError::IllegalArgument {
            reason: "Invalid boundary scanner type: chars".to_owned(),
        });
    }
    if text.is_empty() || cfg.highlight_type == HighlightType::Semantic {
        return Ok(Vec::new());
    }

    let analyzer_name = prepared.index_analyzer.as_str();
    let extracted = &prepared.extracted;
    let matched = &prepared.matched;

    if extracted.is_empty() && matched.iter().all(|(_, _, terms)| terms.is_empty()) {
        return Ok(no_match_fallback(
            text,
            cfg,
            ctx.analyzer_registry,
            analyzer_name,
        ));
    }

    // `plain` breaks and marks the text the way Lucene's plain highlighter does.
    if cfg.highlight_type == HighlightType::Plain {
        let frags =
            plain::plain_fragments(text, extracted, ctx.analyzer_registry, analyzer_name, cfg);
        return Ok(
            if frags.is_empty()
                && matches!(
                    extract::analyzer_kind(analyzer_name),
                    extract::AnalyzerKind::Shingle(..)
                )
            {
                no_match_fallback(text, cfg, ctx.analyzer_registry, analyzer_name)
            } else {
                frags
            },
        );
    }

    // Analysis stops at the first token that starts beyond the limit, unless the index keeps
    // the offsets.
    let max_offset = if cfg.highlight_type == HighlightType::Unified
        && !ctx.stored_offsets.is_some_and(|check| check(field))
    {
        cfg.max_analyzer_offset
    } else {
        None
    };

    // Offset extraction:
    // - `Plain` always re-analyzes on the fly.
    // - `Unified` attempts Section 3 (`POSITIONS_OFFSETS`) first, then falls back cleanly.
    let mut analyzer_groups: Vec<(&str, Vec<&ExtractedQueryTerms>)> = Vec::new();
    let stored_spans = match (cfg.highlight_type, ctx.segment, ctx.doc_id) {
        (HighlightType::Unified, Some(seg), Some(doc_id)) => {
            extract_spans_from_positions_offsets(seg, doc_id, field, text, extracted, ctx.sec)?
        }
        _ => None,
    };

    let mut spans = if let Some(mut pos_spans) = stored_spans {
        plain::retain_phrase_matches(
            text,
            extracted,
            ctx.analyzer_registry,
            analyzer_name,
            &mut pos_spans,
        );
        if let Some(limit) = max_offset {
            pos_spans.retain(|s| s.start_utf16 as usize <= limit);
        }
        pos_spans
    } else {
        if !extracted.is_empty() {
            analyzer_groups.push((analyzer_name, vec![extracted]));
        }
        Vec::new()
    };

    for (_, index_analyzer, terms) in matched {
        if terms.is_empty() {
            continue;
        }
        if let Some((_, list)) = analyzer_groups
            .iter_mut()
            .find(|(name, _)| *name == index_analyzer.as_str())
        {
            list.push(terms);
        } else {
            analyzer_groups.push((index_analyzer.as_str(), vec![terms]));
        }
    }

    for (group_analyzer, group_terms) in analyzer_groups {
        let mut more = extract::extract_spans_multi(
            text,
            &group_terms,
            ctx.analyzer_registry,
            group_analyzer,
            max_offset,
        );
        spans.append(&mut more);
    }
    if !matched.is_empty() {
        spans.sort_by_key(|s| (s.start_byte, s.end_byte, s.term_id));
        spans.dedup_by_key(|s| (s.start_byte, s.end_byte));
    }
    if spans.is_empty() {
        return Ok(no_match_fallback(
            text,
            cfg,
            ctx.analyzer_registry,
            analyzer_name,
        ));
    }

    let passages = scoring::select_passages_inner(
        text,
        &spans,
        cfg.highlight_type,
        cfg.boundary_scanner,
        cfg.fragment_size,
        cfg.number_of_fragments,
        cfg.order,
        split_para_sep,
    );

    let mut out = Vec::with_capacity(passages.len());
    for p in passages {
        out.push(render_passage(
            text,
            p.start_byte,
            p.end_byte,
            &spans,
            cfg.pre_tags,
            cfg.post_tags,
            cfg.html,
        ));
    }
    Ok(out)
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

    // Semantic highlighting runs out-of-band after FLS/DLS filtering and shard locks are released.
    if cfg.highlight_type == HighlightType::Semantic {
        return Ok(Vec::new());
    }

    if cfg.highlight_type == HighlightType::Fvh {
        return fvh_field(field, &[text], query, &cfg, ctx);
    }

    let prepared = prepare_highlight_field(
        field,
        query,
        &cfg,
        ctx.analyzer_registry,
        ctx.default_analyzer,
        ctx.field_analyzer,
        ctx.phrases_as_terms,
    );
    highlight_field_prepared(field, text, &cfg, &prepared, ctx)
}

/// Highlights the values of a field with the `fvh` highlighter, which needs the offsets of term
/// vectors and reads `matched_fields` in place of the field.
fn fvh_field(
    field: &str,
    values: &[&str],
    query: &Query,
    cfg: &ResolvedHighlightConfig<'_>,
    ctx: &HighlightContext<'_>,
) -> QuorixResult<Vec<String>> {
    let has_offsets = |name: &str| -> QuorixResult<bool> {
        if let Some(check) = ctx.offset_term_vectors {
            return Ok(check(name));
        }
        match (ctx.segment, ctx.doc_id) {
            (Some(segment), Some(_)) => match segment.field_id_by_name(name, ctx.sec) {
                Some(id) => {
                    let info_offsets = segment
                        .field_info(id, ctx.sec)
                        .is_some_and(|info| info.has_offsets);
                    Ok(info_offsets && segment.try_positions_offsets(id, ctx.sec)?.is_some())
                }
                None => Ok(false),
            },
            _ => Ok(false),
        }
    };
    if !has_offsets(field)? {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "the field [{field}] should be indexed with term vector with position offsets to be used with fast vector highlighter"
            ),
        });
    }
    let own = [field.to_owned()];
    let names = cfg
        .matched_fields
        .filter(|names| !names.is_empty())
        .unwrap_or(&own);
    let query = cfg.highlight_query.unwrap_or(query);
    let mut seen = std::collections::BTreeSet::new();
    let mut valid_names: Vec<&str> = Vec::new();
    for name in names {
        if seen.insert(name.as_str()) && has_offsets(name)? {
            valid_names.push(name.as_str());
        }
    }
    let fields: Vec<fvh::FieldTerms> = valid_names
        .into_iter()
        .map(|name| {
            let mapped = ctx.field_analyzer.and_then(|lookup| lookup(name));
            let (index, search) = match mapped {
                Some((index, search)) => (index.clone(), search.unwrap_or(index)),
                None => (
                    ctx.default_analyzer.to_owned(),
                    ctx.default_analyzer.to_owned(),
                ),
            };
            fvh::FieldTerms {
                terms: extract_query_terms(
                    query,
                    name,
                    cfg.require_field_match,
                    ctx.analyzer_registry,
                    &search,
                ),
                analyzer: index,
            }
        })
        .collect();
    fvh::fvh_fragments(values, &fields, ctx.analyzer_registry, cfg)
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
        let fvh = request.resolve_for_field(field);
        if fvh.highlight_type == HighlightType::Semantic {
            continue;
        }
        let frags = if fvh.highlight_type == HighlightType::Fvh {
            fvh_field(field, &values, query, &fvh, ctx)?
        } else if let [text] = values.as_slice() {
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
                phrases_as_terms: ctx.phrases_as_terms,
                stored_offsets: ctx.stored_offsets,
            };
            let resolved = request.resolve_for_field(field);
            if resolved.highlight_type == HighlightType::Unified && resolved.number_of_fragments > 0
            {
                // The unified highlighter sees all values as one text, split by paragraph marks.
                let joined = values.join("\u{2029}");
                let prepared = prepare_highlight_field(
                    field,
                    query,
                    &resolved,
                    single.analyzer_registry,
                    single.default_analyzer,
                    single.field_analyzer,
                    single.phrases_as_terms,
                );
                highlight_field_prepared_joined(field, &joined, &resolved, &prepared, &single)?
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
            let base = match extract::analyzer_kind(analyzer_name) {
                extract::AnalyzerKind::Plain(name)
                | extract::AnalyzerKind::SaytRoot(name)
                | extract::AnalyzerKind::Shingle(_, name) => name,
            };
            let mut end = 0_usize;
            if let Some(analyzer) = registry.get(base).or_else(|| registry.get("standard")) {
                use quorix_analysis::{AnalysisScratch, TokenStream as _};
                let buf_cap = if analyzer.char_filter_count() > 0 || analyzer.has_stream_filter() {
                    text.len()
                } else {
                    64
                };
                let mut scratch = AnalysisScratch::with_capacity(
                    buf_cap,
                    16,
                    analyzer.char_filter_count(),
                    analyzer.token_filter_count(),
                );
                let mut stream = analyzer.pipeline(text, &mut scratch);
                while let Some(tok) = stream.next_token() {
                    let end_u16 = tok.end_utf16 as usize;
                    if end_u16 >= size {
                        if end_u16 == size {
                            end = size;
                        }
                        break;
                    }
                    end = end_u16;
                }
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
        // `fvh` cuts its excerpt itself; `semantic` handles its own `no_match_size`.
        HighlightType::Fvh | HighlightType::Semantic => 0,
    };
    let slice = if cfg.highlight_type == HighlightType::Unified {
        let mut s = &text[..end];
        if let Some(pos) = s.find('\u{2029}') {
            s = &s[..pos];
        }
        s.trim_end_matches('\0').trim_matches(|c| c <= ' ')
    } else {
        &text[..end]
    };
    if slice.is_empty() {
        Vec::new()
    } else {
        // The plain highlighter does not escape its excerpt.
        let html = cfg.html && cfg.highlight_type == HighlightType::Unified;
        vec![render::encode_text(slice, html).into_owned()]
    }
}

#[cfg(test)]
mod tests {
    use quorix_analysis::AnalyzerRegistry;
    use quorix_common::SecurityContext;

    use super::{HighlightContext, highlight_field, parse_highlight_request};
    use crate::dsl::parse_query_dsl;
    use crate::{sayt_root_analyzer, shingle_analyzer};

    const TEXT: &str = "quick brown fox jump lazy dog";

    type Analyzers = (String, Option<String>);

    fn run(
        field: &str,
        query: &str,
        highlight: &str,
        text: &str,
        analyzers: &dyn Fn(&str) -> Option<Analyzers>,
    ) -> Vec<String> {
        let registry = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let mut ctx = HighlightContext::without_segment(&registry, &sec);
        ctx.field_analyzer = Some(analyzers);
        let query = parse_query_dsl(query).unwrap();
        let request = parse_highlight_request(highlight).unwrap();
        highlight_field(field, text, &query, &request, &ctx).unwrap()
    }

    fn sayt(field: &str) -> Option<Analyzers> {
        match field {
            "a" => Some((sayt_root_analyzer("simple"), None)),
            "a._2gram" => Some((shingle_analyzer(2, "simple"), None)),
            _ => None,
        }
    }

    #[test]
    fn the_prefix_of_a_bool_prefix_belongs_to_the_prefix_sub_field() {
        let query = r#"{"multi_match":{"query":"brown fox ju","type":"bool_prefix","fields":["a","a._2gram"]}}"#;
        let hl = |field: &str| {
            let spec = format!(r#"{{"fields":{{"{field}":{{"type":"unified"}}}}}}"#);
            run(field, query, &spec, TEXT, &sayt)
        };
        assert_eq!(hl("a"), ["quick <em>brown</em> <em>fox</em> jump lazy dog"]);
        // The shingles of a sub-field are complete words: its last one is no prefix.
        assert_eq!(hl("a._2gram"), ["quick <em>brown fox</em> jump lazy dog"]);
    }

    #[test]
    fn matched_fields_add_what_their_analyzers_find() {
        let analyzers = |field: &str| match field {
            "t" => Some(("stop".to_owned(), None)),
            "t.plain" => Some(("standard".to_owned(), None)),
            _ => None,
        };
        let query = r#"{"multi_match":{"query":"the dog","fields":["t","t.plain"]}}"#;
        let text = "What jumps over the lazy dog?";
        let plain = run(
            "t",
            query,
            r#"{"fields":{"t":{"type":"unified"}}}"#,
            text,
            &analyzers,
        );
        assert_eq!(plain, ["What jumps over the lazy <em>dog</em>?"]);
        let matched = run(
            "t",
            query,
            r#"{"fields":{"t":{"type":"unified","matched_fields":["t.plain"]}}}"#,
            text,
            &analyzers,
        );
        assert_eq!(matched, ["What jumps over <em>the</em> lazy <em>dog</em>?"]);
    }

    #[test]
    fn the_unified_analysis_limit_keeps_the_text_and_drops_later_matches() {
        let text = "The quick brown fox went to the forest and saw another fox.";
        let spec = r#"{"fields":{"t":{"type":"unified","max_analyzer_offset":10}}}"#;
        let none = |_: &str| None;
        let quick = run("t", r#"{"match":{"t":"quick"}}"#, spec, text, &none);
        assert_eq!(
            quick,
            ["The <em>quick</em> brown fox went to the forest and saw another fox."]
        );
        let fox = run("t", r#"{"match":{"t":"fox"}}"#, spec, text, &none);
        assert!(fox.is_empty());
    }

    #[test]
    fn unified_chars_boundary_scanner_allowed_for_whole_field() {
        let none = |_: &str| None;
        let ok = run(
            "t",
            r#"{"match":{"t":"fox"}}"#,
            r#"{"fields":{"t":{"type":"unified","boundary_scanner":"chars","number_of_fragments":0}}}"#,
            TEXT,
            &none,
        );
        assert_eq!(ok, ["quick brown <em>fox</em> jump lazy dog"]);

        let registry = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let ctx = HighlightContext::without_segment(&registry, &sec);
        let query = parse_query_dsl(r#"{"match":{"t":"fox"}}"#).unwrap();
        let request = parse_highlight_request(
            r#"{"fields":{"t":{"type":"unified","boundary_scanner":"chars","number_of_fragments":2}}}"#,
        )
        .unwrap();
        let err = highlight_field("t", TEXT, &query, &request, &ctx).unwrap_err();
        assert!(
            err.to_string()
                .contains("Invalid boundary scanner type: chars")
        );
    }
}
