//! FST-backed `synonym` and `synonym_graph` token filters.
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

/// Outputs of one input phrase and whether the original tokens are kept.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct RawEntry {
    outputs: Vec<Vec<String>>,
    keep_orig: bool,
}

impl RawEntry {
    fn add(&mut self, output: &[String], keep_orig: bool) {
        if !self.outputs.iter().any(|o| o.as_slice() == output) {
            self.outputs.push(output.to_vec());
        }
        self.keep_orig |= keep_orig;
    }
}

/// Compiled entry of the dictionary.
#[derive(Debug, Clone)]
struct MapEntry {
    outputs: Vec<SynonymOutput>,
    keep_orig: bool,
}

/// Compiled FST-backed synonym dictionary shared between [`SynonymFilter`] and [`SynonymGraphFilter`].
#[derive(Clone)]
pub struct SynonymMap {
    /// FST mapping normalized phrase key (terms joined by `\x1f`) to an index into `entries`.
    fst: Map<Vec<u8>>,
    /// For each entry index, the list of output term sequences.
    entries: Vec<MapEntry>,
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
        Self::build_with(config, None)
    }

    /// Compiles a [`SynonymMap`], reading the rules through `analyze` when given.
    pub fn build_with(
        config: &SynonymConfig,
        analyze: Option<PhraseAnalyzer<'_>>,
    ) -> QuorixResult<Self> {
        let mut raw_map: BTreeMap<String, RawEntry> = BTreeMap::new();
        let mut max_input_len = 1usize;

        match config.format {
            SynonymFormat::Solr => {
                for rule in &config.rules {
                    let trimmed = rule.trim();
                    if trimmed.is_empty() || trimmed.starts_with('#') {
                        continue;
                    }
                    if let Err(err) = parse_solr_rule(
                        trimmed,
                        config.expand,
                        config.ignore_case,
                        analyze,
                        &mut raw_map,
                    ) && !config.lenient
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
                    match parse_wordnet_line(trimmed, config.ignore_case, analyze) {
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
                        for (i, input) in group.iter().enumerate() {
                            let entry = raw_map.entry(join_key(input)).or_default();
                            for (j, out) in group.iter().enumerate() {
                                if i != j {
                                    entry.add(out, true);
                                }
                            }
                        }
                    } else {
                        let canonical = group[0].clone();
                        for input in &group {
                            raw_map
                                .entry(join_key(input))
                                .or_default()
                                .add(&canonical, false);
                        }
                    }
                }
            }
        }

        // Build strictly sorted FST map.
        let mut fst_builder = fst::MapBuilder::memory();
        let mut entries = Vec::with_capacity(raw_map.len());
        for (key, raw) in raw_map {
            let input_len = key.split(KEY_SEP).count();
            if input_len > max_input_len {
                max_input_len = input_len;
            }
            let idx = u64::try_from(entries.len()).map_err(|_| QuorixError::IllegalArgument {
                reason: "synonym map exceeded u64 entry limit".to_owned(),
            })?;
            entries.push(MapEntry {
                outputs: raw
                    .outputs
                    .into_iter()
                    .map(|terms| SynonymOutput { terms })
                    .collect(),
                keep_orig: raw.keep_orig,
            });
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
    fn lookup(&self, key: &str) -> Option<&MapEntry> {
        let idx = self.fst.get(key.as_bytes())?;
        self.entries.get(idx as usize)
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

/// Callback turning one rule phrase into its terms (the analyzer in front of the filter).
pub type PhraseAnalyzer<'a> = &'a dyn Fn(&str) -> Vec<String>;

fn split_phrase(raw: &str, ignore_case: bool, analyze: Option<PhraseAnalyzer<'_>>) -> Vec<String> {
    if let Some(analyze) = analyze {
        let unescaped = raw.replace("\\,", ",");
        return analyze(unescaped.trim())
            .into_iter()
            .map(|t| if ignore_case { t.to_lowercase() } else { t })
            .collect();
    }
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
    analyze: Option<PhraseAnalyzer<'_>>,
    out: &mut BTreeMap<String, RawEntry>,
) -> QuorixResult<()> {
    if let Some((lhs, rhs)) = line.split_once("=>") {
        let inputs = parse_csv_phrases(lhs, ignore_case, analyze)?;
        let outputs = parse_csv_phrases(rhs, ignore_case, analyze)?;
        if inputs.is_empty() || outputs.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("invalid synonym rule [{line}]"),
            });
        }
        for input in &inputs {
            let entry = out.entry(join_key(input)).or_default();
            for o in &outputs {
                entry.add(o, false);
            }
        }
    } else {
        let group = parse_csv_phrases(line, ignore_case, analyze)?;
        if group.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("invalid synonym rule [{line}]"),
            });
        }
        if expand {
            for (i, input) in group.iter().enumerate() {
                let entry = out.entry(join_key(input)).or_default();
                for (j, o) in group.iter().enumerate() {
                    if i != j {
                        entry.add(o, true);
                    }
                }
            }
        } else {
            let canonical = group[0].clone();
            for input in &group {
                out.entry(join_key(input))
                    .or_default()
                    .add(&canonical, false);
            }
        }
    }
    Ok(())
}

fn parse_csv_phrases(
    raw: &str,
    ignore_case: bool,
    analyze: Option<PhraseAnalyzer<'_>>,
) -> QuorixResult<Vec<Vec<String>>> {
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
            let terms = split_phrase(&current, ignore_case, analyze);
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
    let terms = split_phrase(&current, ignore_case, analyze);
    if !terms.is_empty() {
        phrases.push(terms);
    }
    Ok(phrases)
}

fn parse_wordnet_line(
    line: &str,
    ignore_case: bool,
    analyze: Option<PhraseAnalyzer<'_>>,
) -> QuorixResult<(String, Vec<String>)> {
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
    let terms = split_phrase(&word, ignore_case, analyze);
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
) -> Option<(usize, &'a MapEntry)> {
    let max_len = map.max_input_len.min(tokens.len().saturating_sub(start));
    let mut best: Option<(usize, &'a MapEntry)> = None;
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
        if let Some(entry) = map.lookup(&key) {
            best = Some((len, entry));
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
    /// Builds a [`SynonymFilter`], reading the rules through `analyze`.
    pub fn from_config_with(
        config: &SynonymConfig,
        analyze: Option<PhraseAnalyzer<'_>>,
    ) -> QuorixResult<Self> {
        Ok(Self {
            map: SynonymMap::build_with(config, analyze)?,
        })
    }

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

/// One token waiting for its place in the flat synonym output.
enum SlotToken {
    Input(usize),
    Word {
        text: String,
        start_utf16: u32,
        end_utf16: u32,
        pos_len: u32,
    },
}

/// A matched stretch of input tokens.
struct Match<'a> {
    first: usize,
    len: usize,
    entry: &'a MapEntry,
}

/// Finds the non-overlapping, leftmost-longest matches over `tokens`.
fn find_matches<'a>(map: &'a SynonymMap, tokens: &[CapturedToken]) -> Vec<Match<'a>> {
    let mut found = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if let Some((len, entry)) = longest_match(map, tokens, i) {
            found.push(Match {
                first: i,
                len,
                entry,
            });
            i += len;
        } else {
            i += 1;
        }
    }
    found
}

impl TokenFilter for SynonymFilter {
    fn may_emit_graph(&self) -> bool {
        true
    }

    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let tokens = capture_tokens(src);
        if tokens.is_empty() {
            return;
        }
        let matches = find_matches(&self.map, &tokens);
        let mut positions = Vec::with_capacity(tokens.len());
        let mut cursor = 0u32;
        for (idx, tok) in tokens.iter().enumerate() {
            cursor = if idx == 0 { 0 } else { cursor + tok.pos_inc };
            positions.push(cursor);
        }
        // Input tokens first, then the synonym words, per position.
        let mut consumed = vec![false; tokens.len()];
        let mut keep = vec![true; tokens.len()];
        for m in &matches {
            for t in m.first..m.first + m.len {
                consumed[t] = true;
                keep[t] = m.entry.keep_orig;
            }
        }
        let mut slots: BTreeMap<u32, Vec<SlotToken>> = BTreeMap::new();
        for (idx, pos) in positions.iter().enumerate() {
            if keep[idx] {
                slots.entry(*pos).or_default().push(SlotToken::Input(idx));
            }
        }
        // Slot head increments: input tokens keep theirs, output-only heads get 1,
        // the head of a match start takes the increment of the first matched token.
        let mut head_inc: BTreeMap<u32, u32> = BTreeMap::new();
        let last_token = tokens.len() - 1;
        for m in &matches {
            let start_pos = positions[m.first];
            let first = &tokens[m.first];
            let last = &tokens[m.first + m.len - 1];
            for output in &m.entry.outputs {
                let words = output.terms.len();
                for (j, term) in output.terms.iter().enumerate() {
                    let slot = start_pos + j as u32;
                    let (start_utf16, end_utf16) = if words == 1 {
                        (first.start_utf16, last.end_utf16)
                    } else {
                        let at = positions
                            .iter()
                            .position(|p| *p == slot)
                            .unwrap_or(last_token);
                        (tokens[at].start_utf16, tokens[at].end_utf16)
                    };
                    let pos_len = if words == 1 && m.entry.keep_orig && m.len > 1 {
                        m.len as u32
                    } else {
                        1
                    };
                    slots.entry(slot).or_default().push(SlotToken::Word {
                        text: term.clone(),
                        start_utf16,
                        end_utf16,
                        pos_len,
                    });
                    if j == 0 {
                        head_inc.entry(slot).or_insert(first.pos_inc);
                    }
                }
            }
        }
        for (slot, list) in &slots {
            for (n, item) in list.iter().enumerate() {
                match item {
                    SlotToken::Input(idx) => {
                        let tok = &tokens[*idx];
                        let pos_inc = if n == 0 { tok.pos_inc } else { 0 };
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
                    SlotToken::Word {
                        text,
                        start_utf16,
                        end_utf16,
                        pos_len,
                    } => {
                        let pos_inc = if n == 0 {
                            head_inc.get(slot).copied().unwrap_or(1)
                        } else {
                            0
                        };
                        dst.push_token_with_keyword(
                            text,
                            *start_utf16,
                            *end_utf16,
                            pos_inc,
                            *pos_len,
                            TokenKind::Synonym,
                            false,
                        );
                    }
                }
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

    /// Builds a [`SynonymGraphFilter`], reading the rules through `analyze`.
    pub fn from_config_with(
        config: &SynonymConfig,
        analyze: Option<PhraseAnalyzer<'_>>,
    ) -> QuorixResult<Self> {
        Ok(Self {
            map: SynonymMap::build_with(config, analyze)?,
        })
    }

    /// Returns a reference to the compiled FST [`SynonymMap`].
    #[must_use]
    pub const fn map(&self) -> &SynonymMap {
        &self.map
    }
}

/// Where a graph token starts or ends: an input position or a node made for a synonym path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum GraphNode {
    Input(u32),
    Synthetic(u32, u32),
}

struct GraphToken {
    text: String,
    start_utf16: u32,
    end_utf16: u32,
    kind: TokenKind,
    is_keyword: bool,
    start: GraphNode,
    end: GraphNode,
    /// Own increment for an input token that starts a new position.
    input_inc: u32,
}

impl TokenFilter for SynonymGraphFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn may_emit_graph(&self) -> bool {
        true
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let tokens = capture_tokens(src);
        if tokens.is_empty() {
            return;
        }
        let mut starts = Vec::with_capacity(tokens.len());
        let mut cursor = 0u32;
        for (idx, tok) in tokens.iter().enumerate() {
            cursor = if idx == 0 {
                tok.pos_inc
            } else {
                cursor + tok.pos_inc
            };
            starts.push(cursor);
        }
        let input_token = |idx: usize| GraphToken {
            text: tokens[idx].text.clone(),
            start_utf16: tokens[idx].start_utf16,
            end_utf16: tokens[idx].end_utf16,
            kind: tokens[idx].kind,
            is_keyword: tokens[idx].is_keyword,
            start: GraphNode::Input(starts[idx]),
            end: GraphNode::Input(starts[idx] + tokens[idx].pos_len.max(1)),
            input_inc: tokens[idx].pos_inc,
        };
        let mut emitted: Vec<GraphToken> = Vec::with_capacity(tokens.len());
        let mut i = 0usize;
        let mut match_id = 0u32;
        while i < tokens.len() {
            let Some((len, entry)) = longest_match(&self.map, &tokens, i) else {
                emitted.push(input_token(i));
                i += 1;
                continue;
            };
            match_id += 1;
            let first = &tokens[i];
            let last = &tokens[i + len - 1];
            let synthetic = entry
                .outputs
                .iter()
                .map(|o| o.terms.len().saturating_sub(1))
                .max()
                .unwrap_or(0) as u32;
            let match_end =
                GraphNode::Input(starts[i + len - 1] + tokens[i + len - 1].pos_len.max(1));
            // (timeline index, token) pairs, sorted stably by timeline.
            let mut local: Vec<(u32, GraphToken)> = Vec::new();
            for output in &entry.outputs {
                let words = output.terms.len();
                for (j, term) in output.terms.iter().enumerate() {
                    let start = if j == 0 {
                        GraphNode::Input(starts[i])
                    } else {
                        GraphNode::Synthetic(match_id, j as u32)
                    };
                    let end = if j + 1 == words {
                        match_end
                    } else {
                        GraphNode::Synthetic(match_id, j as u32 + 1)
                    };
                    local.push((
                        j as u32,
                        GraphToken {
                            text: term.clone(),
                            start_utf16: first.start_utf16,
                            end_utf16: last.end_utf16,
                            kind: TokenKind::Synonym,
                            is_keyword: false,
                            start,
                            end,
                            input_inc: 1,
                        },
                    ));
                }
            }
            if entry.keep_orig {
                for t in i..i + len {
                    let timeline = if t == i {
                        0
                    } else {
                        synthetic + (starts[t] - starts[i])
                    };
                    local.push((timeline, input_token(t)));
                }
            }
            local.sort_by_key(|(timeline, _)| *timeline);
            emitted.extend(local.into_iter().map(|(_, t)| t));
            i += len;
        }

        // Number the nodes in order of first use as a start.
        let mut number: std::collections::HashMap<GraphNode, i64> =
            std::collections::HashMap::new();
        let mut previous_number = -1i64;
        let mut max_number = -1i64;
        let mut starts_numbered = Vec::with_capacity(emitted.len());
        for t in &emitted {
            let n = if let Some(n) = number.get(&t.start) {
                *n
            } else {
                let step = if matches!(t.start, GraphNode::Input(_)) {
                    i64::from(t.input_inc.max(1))
                } else {
                    1
                };
                let n = max_number + step;
                number.insert(t.start, n);
                max_number = n;
                n
            };
            starts_numbered.push(n);
        }
        let mut trailing = max_number;
        let mut ends_numbered = Vec::with_capacity(emitted.len());
        for t in &emitted {
            let n = *number.entry(t.end).or_insert_with(|| {
                trailing += 1;
                trailing
            });
            ends_numbered.push(n);
        }
        for (idx, t) in emitted.iter().enumerate() {
            let start = starts_numbered[idx];
            let pos_inc = u32::try_from((start - previous_number).max(0)).unwrap_or(u32::MAX);
            let pos_len = u32::try_from((ends_numbered[idx] - start).max(1)).unwrap_or(1);
            dst.push_token_with_keyword(
                &t.text,
                t.start_utf16,
                t.end_utf16,
                pos_inc,
                pos_len,
                t.kind,
                t.is_keyword,
            );
            previous_number = start;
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
        assert_eq!(out[0], ("new".to_owned(), 1, 1, TokenKind::Synonym));
        assert_eq!(out[1], ("ny".to_owned(), 0, 2, TokenKind::Word));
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
        assert_eq!(out[0].0, "fast");
        assert_eq!(out[0].3, TokenKind::Synonym);
        assert_eq!(out[1].0, "quick");
        assert_eq!(out[1].1, 0);
    }
}
