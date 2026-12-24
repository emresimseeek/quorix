//! Token view of an analyzer for the suggesters: shingle and synonym markers plus the shape of
//! the shingle filter of an analyzer.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use quorix_analysis::{AnalysisScratch, AnalyzerRegistry, TokenKind, TokenStream as _};
use quorix_common::{QuorixError, QuorixResult};

/// One analyzed token of a suggest text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuggestToken {
    /// Analyzed term text.
    pub term: String,
    /// Position increment to the previous token.
    pub pos_inc: u32,
    /// Start of the token in the text, in UTF-16 units.
    pub start_offset: usize,
    /// End of the token in the text, in UTF-16 units.
    pub end_offset: usize,
    /// The token comes from a shingle filter and has more than one word.
    pub shingle: bool,
    /// The token is a synonym.
    pub synonym: bool,
}

/// Shape of the shingle filter in an analyzer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShingleShape {
    /// Smallest shingle in words.
    pub min_size: usize,
    /// Largest shingle in words.
    pub max_size: usize,
    /// Whether single words are emitted besides the shingles.
    pub output_unigrams: bool,
}

fn run(
    analyzers: &AnalyzerRegistry,
    analyzer: &str,
    text: &str,
) -> QuorixResult<Vec<SuggestToken>> {
    let analyzer = analyzers
        .get(analyzer)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("analyzer [{analyzer}] doesn't exists"),
        })?;
    let mut scratch = AnalysisScratch::with_capacity(
        text.len(),
        16,
        analyzer.char_filter_count(),
        analyzer.token_filter_count(),
    );
    let mut stream = analyzer.pipeline(text, &mut scratch);
    let mut tokens = Vec::new();
    while let Some(tok) = stream.next_token() {
        tokens.push(SuggestToken {
            term: tok.text.to_owned(),
            pos_inc: tok.pos_inc,
            start_offset: tok.start_utf16 as usize,
            end_offset: tok.end_utf16 as usize,
            shingle: tok.kind == TokenKind::Shingle,
            synonym: tok.kind == TokenKind::Synonym,
        });
    }
    Ok(tokens)
}

/// Analyzes `text` with the analyzer named `analyzer`.
pub fn analyze_suggest_tokens(
    analyzers: &AnalyzerRegistry,
    analyzer: &str,
    text: &str,
) -> QuorixResult<Vec<SuggestToken>> {
    run(analyzers, analyzer, text)
}

/// Returns the shape of the shingle filter of `analyzer`, or `None` when it emits no shingles.
pub fn analyzer_shingle_shape(
    analyzers: &AnalyzerRegistry,
    analyzer: &str,
) -> QuorixResult<Option<ShingleShape>> {
    let tokens = run(analyzers, analyzer, "a b c d e f g h i j")?;
    let words = |t: &SuggestToken| t.term.chars().filter(char::is_ascii_lowercase).count();
    let mut shape: Option<ShingleShape> = None;
    let mut unigrams = false;
    for token in &tokens {
        if token.shingle {
            let n = words(token);
            let s = shape.get_or_insert(ShingleShape {
                min_size: n,
                max_size: n,
                output_unigrams: false,
            });
            s.min_size = s.min_size.min(n);
            s.max_size = s.max_size.max(n);
        } else {
            unigrams = true;
        }
    }
    Ok(shape.map(|s| ShingleShape {
        output_unigrams: unigrams,
        ..s
    }))
}
