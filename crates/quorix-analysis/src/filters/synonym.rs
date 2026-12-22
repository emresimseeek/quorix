//! FST-backed `synonym` and `synonym_graph` token filters (`FEATURE-PARITY-INVENTORY §4`).
//!
//! Supports both Solr rule syntax (`a, b => c` and `a, b, c` with `expand`, `lenient`, `updateable`)
//! and WordNet synset syntax (`s(100000001,1,'word',n,1,0).`). Multi-word rules are matched greedily
//! (longest match first) against an [`fst::Map<Vec<u8>>`] keyed by normalized input phrases.
//! `synonym_graph` emits exact `pos_inc` and `pos_len > 1` graph edges with [`TokenKind::Synonym`].

use std::collections::BTreeMap;
use std::fmt;

use fst::Map;
use quorix_common::{QuorixError, QuorixResult};

use crate::pipeline::{TokenBuffer, TokenEmitter, TokenFilter};
use crate::token::{TokenKind, TokenRef};

/// Rule format for synonym dictionaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SynonymFormat {
    /// Solr format: `a, b => c` or `a, b, c`.
    #[default]
    Solr,
    /// WordNet Prolog format: `s(100000001,1,'word',n,1,0).`.
    Wordnet,
}

/// Configuration shared by [`SynonymFilter`] and [`SynonymGraphFilter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynonymConfig {
    /// Parsed synonym rules in Solr or WordNet format.
    pub rules: Vec<String>,
    /// Rule format (`solr` or `wordnet`).
    pub format: SynonymFormat,
    /// When `true`, unmapped groups (`a, b, c`) expand bidirectionally; when `false`, they collapse
    /// to the first term.
    pub expand: bool,
    /// When `true`, malformed rules are silently ignored instead of returning an error.
    pub lenient: bool,
    /// Whether this filter is marked updateable for search-time reloads.
    pub updateable: bool,
    /// Case-insensitive matching flag (default `false`, matching OpenSearch 3.10.1).
    pub ignore_case: bool,
}

impl Default for SynonymConfig {
    fn default() -> Self {
        Self {
            rules: Vec::new(),
            format: SynonymFormat::Solr,
            expand: true,
            lenient: false,
            updateable: false,
            ignore_case: false,
        }
    }
}

/// A compiled synonym output sequence (one or more space-separated terms).
#[derive(Debug, Clone, PartialEq, Eq)]
struct SynonymOutput {
    terms: Vec<String>,
}

/// Compiled FST-backed synonym dictionary shared between [`SynonymFilter`] and [`SynonymGraphFilter`].
#[derive(Clone)]
pub struct SynonymMap {
    /// FST mapping normalized phrase key (terms joined by `\x1f`) to an index into `entries`.
    fst: Map<Vec<u8>>,
    /// For each entry index, the list of output term sequences.
    entries: Vec<Vec<SynonymOutput>>,
    /// Maximum number of input tokens in any rule key.
    max_input_len: usize,
    /// Case-insensitive matching.
    ignore_case: bool,
    /// Whether marked updateable.
    updateable: bool,
}

impl fmt::Debug for SynonymMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SynonymMap")
            .field("entry_count", &self.entries.len())
            .field("max_input_len", &self.max_input_len)
            .field("ignore_case", &self.ignore_case)
            .field("updateable", &self.updateable)
            .finish()
    }
}

const KEY_SEP: char = '\x1f';

impl SynonymMap {
    /// Compiles a [`SynonymMap`] from `config`.
    pub fn build(config: &SynonymConfig) -> QuorixResult<Self> {
        let mut raw_map: BTreeMap<String, Vec<Vec<String>>> = BTreeMap::new();
        let mut max_input_len = 1usize;

        match config.format {
            SynonymFormat::Solr => {
                for rule in &config.rules {
                    let trimmed = rule.trim();
                    if trimmed.is_empty() || trimmed.starts_with('#') {
                        continue;
                    }
                    if let Err(err) =
                        parse_solr_rule(trimmed, config.expand, config.ignore_case, &mut raw_map)
                        && !config.lenient
                    {
                        return Err(err);
                    }
                }
            }
            SynonymFormat::Wordnet => {
                let mut synsets: BTreeMap<String, Vec<Vec<String>>> = BTreeMap::new();
                for rule in &config.rules {
                    let trimmed = rule.trim();
                    if trimmed.is_empty() || trimmed.starts_with('#') {
                        continue;
                    }
                    match parse_wordnet_line(trimmed, config.ignore_case) {
                        Ok((synset_id, terms)) => {
                            synsets.entry(synset_id).or_default().push(terms);
                        }
                        Err(err) => {
                            if !config.lenient {
                                return Err(err);
                            }
                        }
                    }
                }
                for (_id, group) in synsets {
                    if group.len() < 2 {
                        continue;
                    }
                    if config.expand {
                        for input in &group {
                            let key = join_key(input);
                            let targets = raw_map.entry(key).or_default();
                            for out in &group {
                                if !targets.contains(out) {
                                    targets.push(out.clone());
                                }
                            }
                        }
                    } else {
                        let canonical = group[0].clone();
                        for input in &group {
                            let key = join_key(input);
                            let targets = raw_map.entry(key).or_default();
                            if !targets.contains(&canonical) {
                                targets.push(canonical.clone());
                            }
                        }
                    }
                }
            }
        }

        // Build strictly sorted FST map.
        let mut fst_builder = fst::MapBuilder::memory();
        let mut entries = Vec::with_capacity(raw_map.len());
        for (key, outs) in raw_map {
            let input_len = key.split(KEY_SEP).count();
            if input_len > max_input_len {
                max_input_len = input_len;
            }
            let idx = u64::try_from(entries.len()).map_err(|_| QuorixError::IllegalArgument {
                reason: "synonym map exceeded u64 entry limit".to_owned(),
            })?;
            entries.push(
                outs.into_iter()
                    .map(|terms| SynonymOutput { terms })
                    .collect(),
            );
            fst_builder
                .insert(key.as_bytes(), idx)
                .map_err(|e| QuorixError::IllegalArgument {
                    reason: format!("failed to build synonym FST: {e}"),
                })?;
        }
        let fst = fst_builder.into_map();

        Ok(Self {
            fst,
            entries,
            max_input_len,
            ignore_case: config.ignore_case,
            updateable: config.updateable,
        })
    }

    /// Returns the number of distinct input phrase keys stored in the FST.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no synonym rules are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns `true` if this map is configured as updateable.
    #[must_use]
    pub const fn is_updateable(&self) -> bool {
        self.updateable
    }

    /// Looks up an exact phrase (already normalized according to `ignore_case`).
    fn lookup(&self, key: &str) -> Option<&[SynonymOutput]> {
        let idx = self.fst.get(key.as_bytes())?;
        self.entries.get(idx as usize).map(Vec::as_slice)
    }

    fn normalize(&self, term: &str) -> String {
        if self.ignore_case {
            term.to_lowercase()
        } else {
            term.to_owned()
        }
    }
}

fn join_key(terms: &[String]) -> String {
    let mut out = String::new();
    for (i, t) in terms.iter().enumerate() {
        if i > 0 {
            out.push(KEY_SEP);
        }
        out.push_str(t);
    }
    out
}

fn split_phrase(raw: &str, ignore_case: bool) -> Vec<String> {
    raw.split_whitespace()
        .map(|s| {
            let unescaped = s.replace("\\,", ",");
            if ignore_case {
                unescaped.to_lowercase()
            } else {
                unescaped
            }
        })
        .collect()
}

fn parse_solr_rule(
    line: &str,
    expand: bool,
    ignore_case: bool,
    out: &mut BTreeMap<String, Vec<Vec<String>>>,
) -> QuorixResult<()> {
    if let Some((lhs, rhs)) = line.split_once("=>") {
        let inputs = parse_csv_phrases(lhs, ignore_case)?;
        let outputs = parse_csv_phrases(rhs, ignore_case)?;
        if inputs.is_empty() || outputs.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("invalid synonym rule [{line}]"),
            });
        }
        for input in &inputs {
            let key = join_key(input);
            let entry = out.entry(key).or_default();
            for o in &outputs {
                if !entry.contains(o) {
                    entry.push(o.clone());
                }
            }
        }
    } else {
        let group = parse_csv_phrases(line, ignore_case)?;
        if group.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("invalid synonym rule [{line}]"),
            });
        }
        if expand {
            for input in &group {
                let key = join_key(input);
                let entry = out.entry(key).or_default();
                for o in &group {
                    if !entry.contains(o) {
                        entry.push(o.clone());
                    }
                }
            }
        } else {
            let canonical = group[0].clone();
            for input in &group {
                let key = join_key(input);
                let entry = out.entry(key).or_default();
                if !entry.contains(&canonical) {
                    entry.push(canonical.clone());
                }
            }
        }
    }
    Ok(())
}

fn parse_csv_phrases(raw: &str, ignore_case: bool) -> QuorixResult<Vec<Vec<String>>> {
    let mut phrases = Vec::new();
    let mut current = String::new();
    let mut escaped = false;
    for ch in raw.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == ',' {
            let terms = split_phrase(&current, ignore_case);
            if !terms.is_empty() {
                phrases.push(terms);
            }
            current.clear();
        } else {
            current.push(ch);
        }
    }
    if escaped {
        return Err(QuorixError::IllegalArgument {
            reason: format!("trailing escape in synonym list [{raw}]"),
        });
    }
    let terms = split_phrase(&current, ignore_case);
    if !terms.is_empty() {
        phrases.push(terms);
    }
    Ok(phrases)
}

fn parse_wordnet_line(line: &str, ignore_case: bool) -> QuorixResult<(String, Vec<String>)> {
    let inner = line
        .strip_prefix("s(")
        .and_then(|s| s.strip_suffix(")."))
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("invalid WordNet synonym line [{line}]"),
        })?;
    let mut parts = inner.splitn(3, ',');
    let synset_id = parts
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("missing synset id in WordNet line [{line}]"),
        })?;
    let _w_num = parts.next();
    let rest = parts.next().ok_or_else(|| QuorixError::IllegalArgument {
        reason: format!("missing quoted term in WordNet line [{line}]"),
    })?;
    let start_quote = rest
        .find('\'')
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("missing opening quote in WordNet line [{line}]"),
        })?;
    let after_start = &rest[start_quote + 1..];
    let mut word = String::new();
    let mut chars = after_start.chars().peekable();
    let mut closed = false;
    while let Some(ch) = chars.next() {
        if ch == '\'' {
            if chars.peek() == Some(&'\'') {
                word.push('\'');
                chars.next();
            } else {
                closed = true;
                break;
            }
        } else {
            word.push(ch);
        }
    }
    if !closed {
        return Err(QuorixError::IllegalArgument {
            reason: format!("unterminated quote in WordNet line [{line}]"),
        });
    }
    let terms = split_phrase(&word, ignore_case);
    if terms.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("empty term in WordNet line [{line}]"),
        });
    }
    Ok((synset_id.to_owned(), terms))
}

/// Captured token for stream-level synonym matching.
#[derive(Debug, Clone)]
struct CapturedToken {
    text: String,
    start_utf16: u32,
    end_utf16: u32,
    pos_inc: u32,
    pos_len: u32,
    kind: TokenKind,
    is_keyword: bool,
}

fn capture_tokens(src: &TokenBuffer) -> Vec<CapturedToken> {
    src.iter_tokens_with_keyword()
        .map(|(t, kw)| CapturedToken {
            text: t.text.to_owned(),
            start_utf16: t.start_utf16,
            end_utf16: t.end_utf16,
            pos_inc: t.pos_inc,
            pos_len: t.pos_len,
            kind: t.kind,
            is_keyword: kw,
        })
        .collect()
}

/// Finds the longest FST match starting at `tokens[start]`.
/// Returns `(matched_len, outputs)`.
fn longest_match<'a>(
    map: &'a SynonymMap,
    tokens: &[CapturedToken],
    start: usize,
) -> Option<(usize, &'a [SynonymOutput])> {
    let max_len = map.max_input_len.min(tokens.len().saturating_sub(start));
    let mut best: Option<(usize, &'a [SynonymOutput])> = None;
    let mut key = String::new();
    for len in 1..=max_len {
        let tok = &tokens[start + len - 1];
        // Multi-word synonym matching requires consecutive positions (`pos_inc > 0` for non-first).
        if len > 1 && tok.pos_inc == 0 {
            break;
        }
        if len > 1 {
            key.push(KEY_SEP);
        }
        key.push_str(&map.normalize(&tok.text));
        if let Some(outputs) = map.lookup(&key) {
            best = Some((len, outputs));
        }
    }
    best
}

/// FST-backed `synonym` token filter (flat/non-graph synonym expansion).
#[derive(Debug, Clone)]
pub struct SynonymFilter {
    map: SynonymMap,
}

impl SynonymFilter {
    /// Builds a [`SynonymFilter`] from `config`.
    pub fn from_config(config: &SynonymConfig) -> QuorixResult<Self> {
        Ok(Self {
            map: SynonymMap::build(config)?,
        })
    }

    /// Returns a reference to the compiled FST [`SynonymMap`].
    #[must_use]
    pub const fn map(&self) -> &SynonymMap {
        &self.map
    }
}

impl TokenFilter for SynonymFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let tokens = capture_tokens(src);
        let mut i = 0usize;
        while i < tokens.len() {
            if let Some((match_len, outputs)) = longest_match(&self.map, &tokens, i) {
                let first = &tokens[i];
                let last = &tokens[i + match_len - 1];
                let start_utf16 = first.start_utf16;
                let end_utf16 = last.end_utf16;
                let base_pos_inc = first.pos_inc;

                // Determine maximum output length to align flat positions.
                let input_terms: Vec<&str> = tokens[i..i + match_len]
                    .iter()
                    .map(|tok| tok.text.as_str())
                    .collect();
                let original_in_outputs = outputs.iter().any(|o| {
                    o.terms
                        .iter()
                        .map(String::as_str)
                        .eq(input_terms.iter().copied())
                });
                let mut emitted_first = false;
                if original_in_outputs {
                    for (tok_idx, tok) in tokens[i..i + match_len].iter().enumerate() {
                        let pos_inc = if tok_idx == 0 {
                            base_pos_inc
                        } else {
                            tok.pos_inc
                        };
                        dst.push_token_with_keyword(
                            &tok.text,
                            tok.start_utf16,
                            tok.end_utf16,
                            pos_inc,
                            tok.pos_len,
                            tok.kind,
                            tok.is_keyword,
                        );
                    }
                    emitted_first = true;
                }
                for output in outputs {
                    if original_in_outputs
                        && output
                            .terms
                            .iter()
                            .map(String::as_str)
                            .eq(input_terms.iter().copied())
                    {
                        continue;
                    }
                    for (term_idx, term) in output.terms.iter().enumerate() {
                        let pos_inc = if term_idx == 0 {
                            if !emitted_first { base_pos_inc } else { 0 }
                        } else {
                            1
                        };
                        emitted_first = true;
                        dst.push_token_with_keyword(
                            term,
                            start_utf16,
                            end_utf16,
                            pos_inc,
                            1,
                            TokenKind::Synonym,
                            false,
                        );
                    }
                }
                if !emitted_first {
                    for tok in &tokens[i..i + match_len] {
                        dst.push_token_with_keyword(
                            &tok.text,
                            tok.start_utf16,
                            tok.end_utf16,
                            tok.pos_inc,
                            tok.pos_len,
                            tok.kind,
                            tok.is_keyword,
                        );
                    }
                }
                i += match_len;
            } else {
                let tok = &tokens[i];
                dst.push_token_with_keyword(
                    &tok.text,
                    tok.start_utf16,
                    tok.end_utf16,
                    tok.pos_inc,
                    tok.pos_len,
                    tok.kind,
                    tok.is_keyword,
                );
                i += 1;
            }
        }
    }
}

/// FST-backed `synonym_graph` token filter emitting accurate `pos_inc` and `pos_len > 1` graph
/// edges compatible with Lucene's `SynonymGraphFilter` and `FlattenGraphFilter`.
#[derive(Debug, Clone)]
pub struct SynonymGraphFilter {
    map: SynonymMap,
}

impl SynonymGraphFilter {
    /// Builds a [`SynonymGraphFilter`] from `config`.
    pub fn from_config(config: &SynonymConfig) -> QuorixResult<Self> {
        Ok(Self {
            map: SynonymMap::build(config)?,
        })
    }

    /// Returns a reference to the compiled FST [`SynonymMap`].
    #[must_use]
    pub const fn map(&self) -> &SynonymMap {
        &self.map
    }
}

impl TokenFilter for SynonymGraphFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let tokens = capture_tokens(src);
        let mut i = 0usize;
        while i < tokens.len() {
            if let Some((match_len, outputs)) = longest_match(&self.map, &tokens, i) {
                let first = &tokens[i];
                let last = &tokens[i + match_len - 1];
                let start_utf16 = first.start_utf16;
                let end_utf16 = last.end_utf16;
                let base_pos_inc = first.pos_inc;

                // Compute the total graph span from entry node to exit node so single-term
                // synonyms spanning a multi-word input get `pos_len = match_len` (or larger if
                // a parallel synonym path has more terms).
                let max_out_len = outputs.iter().map(|o| o.terms.len()).max().unwrap_or(1);
                let span_len = match_len.max(max_out_len).max(1) as u32;

                // Emit all synonym paths starting at the same graph node.
                // Each path starts with `pos_inc = 0` (except the very first emitted token, which
                // carries `base_pos_inc`). If a path is shorter than `span_len`, its final token
                // carries `pos_len = span_len - (path.len() - 1)` so all paths converge on the
                // exact same exit node.
                let mut emitted_first = false;
                for output in outputs {
                    let path_len = output.terms.len();
                    if path_len == 0 {
                        continue;
                    }
                    // For a single-term synonym over a multi-word match, emit directly with
                    // `pos_len = span_len`.
                    // For multi-term synonyms, emit intermediate nodes with `pos_len = 1` and
                    // stretch the last token to reach the exit node.
                    for (term_idx, term) in output.terms.iter().enumerate() {
                        let pos_inc = if !emitted_first {
                            emitted_first = true;
                            base_pos_inc
                        } else if term_idx == 0 {
                            0
                        } else {
                            1
                        };
                        let pos_len = if term_idx + 1 == path_len {
                            span_len.saturating_sub(term_idx as u32).max(1)
                        } else {
                            1
                        };
                        dst.push_token_with_keyword(
                            term,
                            start_utf16,
                            end_utf16,
                            pos_inc,
                            pos_len,
                            TokenKind::Synonym,
                            false,
                        );
                    }
                }
                i += match_len;
            } else {
                let tok = &tokens[i];
                dst.push_token_with_keyword(
                    &tok.text,
                    tok.start_utf16,
                    tok.end_utf16,
                    tok.pos_inc,
                    tok.pos_len,
                    tok.kind,
                    tok.is_keyword,
                );
                i += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::run_filter_stage;

    fn run_syn(filter: &dyn TokenFilter, words: &[&str]) -> Vec<(String, u32, u32, TokenKind)> {
        let mut src = TokenBuffer::new();
        let mut offset = 0u32;
        for w in words {
            let len = w.encode_utf16().count() as u32;
            src.push_token(w, offset, offset + len, 1, 1, TokenKind::Word);
            offset += len + 1;
        }
        let mut dst = TokenBuffer::new();
        let mut pending = 0u32;
        run_filter_stage(filter, &mut pending, &src, &mut dst);
        dst.iter_tokens()
            .map(|t| (t.text.to_owned(), t.pos_inc, t.pos_len, t.kind))
            .collect()
    }

    #[test]
    fn synonym_graph_multi_word_pos_len() {
        let filter = SynonymGraphFilter::from_config(&SynonymConfig {
            rules: vec!["ny, new york".to_owned()],
            expand: true,
            ..SynonymConfig::default()
        })
        .unwrap();

        let out = run_syn(&filter, &["ny", "city"]);
        assert_eq!(out[0], ("ny".to_owned(), 1, 2, TokenKind::Synonym));
        assert_eq!(out[1], ("new".to_owned(), 0, 1, TokenKind::Synonym));
        assert_eq!(out[2], ("york".to_owned(), 1, 1, TokenKind::Synonym));
        assert_eq!(out[3], ("city".to_owned(), 1, 1, TokenKind::Word));
    }

    #[test]
    fn wordnet_format_parses_and_expands() {
        let filter = SynonymGraphFilter::from_config(&SynonymConfig {
            rules: vec![
                "s(100000001,1,'quick',a,1,0).".to_owned(),
                "s(100000001,2,'fast',a,1,0).".to_owned(),
            ],
            format: SynonymFormat::Wordnet,
            expand: true,
            ..SynonymConfig::default()
        })
        .unwrap();
        let out = run_syn(&filter, &["quick"]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, "quick");
        assert_eq!(out[1].0, "fast");
        assert_eq!(out[1].1, 0);
        assert_eq!(out[1].3, TokenKind::Synonym);
    }
}
