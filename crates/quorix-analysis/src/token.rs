//! Core token types and the zero-copy [`TokenStream`] trait.

use std::fmt;

/// Token classification compatible with Lucene 10 / OpenSearch 3.10.1 token types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TokenKind {
    /// Generic word token (for example from whitespace or simple tokenizers).
    Word,
    /// Numeric token (`<NUM>`).
    Num,
    /// Alphanumeric token (`<ALPHANUM>`).
    Alphanum,
    /// CJK ideographic character/token (`<IDEOGRAPHIC>`).
    Ideographic,
    /// Hiragana character/token (`<HIRAGANA>`).
    Hiragana,
    /// Katakana token (`<KATAKANA>`).
    Katakana,
    /// Hangul token (`<HANGUL>`).
    Hangul,
    /// Emoji sequence token (`<EMOJI>`).
    Emoji,
    /// South and Southeast Asian complex-context token (`<SOUTHEAST_ASIAN>`).
    SoutheastAsian,
    /// Whole-field keyword token (`keyword`).
    Keyword,
    /// Expanded synonym token (`SYNONYM`).
    Synonym,
    /// Fingerprint analyzer aggregated token (`fingerprint`).
    Fingerprint,
    /// Shingle token filter output (`shingle`).
    Shingle,
    /// CJK overlapping bigram (`<DOUBLE>`).
    Double,
    /// CJK character that is output alone (`<SINGLE>`).
    Single,
    /// Trailing possessive token (`<APOSTROPHE>`).
    Apostrophe,
    /// Classic tokenizer CJK character (`<CJ>`).
    Cj,
    /// URL token (`<URL>`).
    Url,
    /// Email address token (`<EMAIL>`).
    Email,
    /// Acronym token such as `U.S.A.` (`<ACRONYM>`).
    Acronym,
    /// Hostname token such as `example.com` (`<HOST>`).
    Host,
    /// Common-grams bigram (`gram`).
    Gram,
    /// Min-hash filter output (`MIN_HASH`).
    MinHash,
    /// Compound word part (`subword`).
    Subword,
    /// Unclassified or custom token (`unknown`).
    #[default]
    Unknown,
}

impl TokenKind {
    /// Returns the canonical OpenSearch/Lucene string representation of this token type.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Word => "word",
            Self::Num => "<NUM>",
            Self::Alphanum => "<ALPHANUM>",
            Self::Ideographic => "<IDEOGRAPHIC>",
            Self::Hiragana => "<HIRAGANA>",
            Self::Katakana => "<KATAKANA>",
            Self::Hangul => "<HANGUL>",
            Self::Emoji => "<EMOJI>",
            Self::SoutheastAsian => "<SOUTHEAST_ASIAN>",
            Self::Keyword => "keyword",
            Self::Synonym => "SYNONYM",
            Self::Fingerprint => "fingerprint",
            Self::Shingle => "shingle",
            Self::Double => "<DOUBLE>",
            Self::Single => "<SINGLE>",
            Self::Apostrophe => "<APOSTROPHE>",
            Self::Cj => "<CJ>",
            Self::Url => "<URL>",
            Self::Email => "<EMAIL>",
            Self::Acronym => "<ACRONYM>",
            Self::Host => "<HOST>",
            Self::Gram => "gram",
            Self::MinHash => "MIN_HASH",
            Self::Subword => "subword",
            Self::Unknown => "unknown",
        }
    }
}

impl fmt::Display for TokenKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Borrowed token view yielded by a [`TokenStream`] with UTF-16 offsets and graph attributes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenRef<'a> {
    /// Token text slice (borrowing input or reusable scratch buffer).
    pub text: &'a str,
    /// Inclusive start offset in UTF-16 code units relative to the original input text.
    pub start_utf16: u32,
    /// Exclusive end offset in UTF-16 code units relative to the original input text.
    pub end_utf16: u32,
    /// Position increment relative to the previous emitted token (`0` stacks at the same slot).
    pub pos_inc: u32,
    /// Position length spanning graph edges (`1` for standard tokens, `> 1` for multi-term edges).
    pub pos_len: u32,
    /// Token classification.
    pub kind: TokenKind,
}

impl TokenRef<'_> {
    /// Copies this borrowed token into an owned [`OwnedToken`].
    #[must_use]
    pub fn to_owned_token(self) -> OwnedToken {
        OwnedToken::from(self)
    }

    /// Returns the token span length in UTF-16 code units.
    #[must_use]
    pub const fn utf16_len(self) -> u32 {
        self.end_utf16.saturating_sub(self.start_utf16)
    }

    /// Returns `true` when this token shares the same position as the previous token (`pos_inc == 0`).
    #[must_use]
    pub const fn is_stacked(self) -> bool {
        self.pos_inc == 0
    }

    /// Returns `true` when this token spans multiple graph positions (`pos_len > 1`).
    #[must_use]
    pub const fn is_multi_position(self) -> bool {
        self.pos_len > 1
    }
}

/// Owned counterpart of [`TokenRef`] for inspection, caching, and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedToken {
    /// Owned token text.
    pub text: String,
    /// Inclusive start offset in UTF-16 code units relative to the original input text.
    pub start_utf16: u32,
    /// Exclusive end offset in UTF-16 code units relative to the original input text.
    pub end_utf16: u32,
    /// Position increment relative to the previous emitted token.
    pub pos_inc: u32,
    /// Position length spanning graph edges.
    pub pos_len: u32,
    /// Token classification.
    pub kind: TokenKind,
}

impl OwnedToken {
    /// Borrows this owned token as a [`TokenRef`].
    #[must_use]
    pub fn as_ref(&self) -> TokenRef<'_> {
        TokenRef {
            text: &self.text,
            start_utf16: self.start_utf16,
            end_utf16: self.end_utf16,
            pos_inc: self.pos_inc,
            pos_len: self.pos_len,
            kind: self.kind,
        }
    }
}

impl From<TokenRef<'_>> for OwnedToken {
    fn from(token: TokenRef<'_>) -> Self {
        Self {
            text: token.text.to_owned(),
            start_utf16: token.start_utf16,
            end_utf16: token.end_utf16,
            pos_inc: token.pos_inc,
            pos_len: token.pos_len,
            kind: token.kind,
        }
    }
}

/// Zero-copy streaming token source.
///
/// Returned [`TokenRef`] values borrow from `self` (either the input text or a reusable scratch
/// buffer) so steady-state iteration performs zero per-token heap allocations.
pub trait TokenStream {
    /// Advances the stream and returns the next token, or `None` at end of input.
    fn next_token<'a>(&'a mut self) -> Option<TokenRef<'a>>;

    /// Drains all remaining tokens into an owned `Vec`.
    fn collect_owned(&mut self) -> Vec<OwnedToken> {
        let mut out = Vec::new();
        while let Some(tok) = self.next_token() {
            out.push(tok.to_owned_token());
        }
        out
    }

    /// Counts all remaining tokens without allocating.
    fn count_tokens(&mut self) -> usize {
        let mut count = 0usize;
        while self.next_token().is_some() {
            count += 1;
        }
        count
    }

    /// Invokes `visit` for each remaining token without allocating.
    fn for_each_token<F>(&mut self, mut visit: F)
    where
        Self: Sized,
        F: FnMut(TokenRef<'_>),
    {
        while let Some(tok) = self.next_token() {
            visit(tok);
        }
    }
}

impl<T: TokenStream + ?Sized> TokenStream for &mut T {
    fn next_token<'a>(&'a mut self) -> Option<TokenRef<'a>> {
        (**self).next_token()
    }
}

impl<T: TokenStream + ?Sized> TokenStream for Box<T> {
    fn next_token<'a>(&'a mut self) -> Option<TokenRef<'a>> {
        (**self).next_token()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SliceStream<'a> {
        tokens: &'a [TokenRef<'a>],
        index: usize,
    }

    impl<'a> TokenStream for SliceStream<'a> {
        fn next_token<'b>(&'b mut self) -> Option<TokenRef<'b>> {
            let tok = *self.tokens.get(self.index)?;
            self.index += 1;
            Some(tok)
        }
    }

    #[test]
    fn token_kind_canonical_strings_and_default() {
        assert_eq!(TokenKind::default(), TokenKind::Unknown);
        let expected = [
            (TokenKind::Word, "word"),
            (TokenKind::Num, "<NUM>"),
            (TokenKind::Alphanum, "<ALPHANUM>"),
            (TokenKind::Ideographic, "<IDEOGRAPHIC>"),
            (TokenKind::Hiragana, "<HIRAGANA>"),
            (TokenKind::Katakana, "<KATAKANA>"),
            (TokenKind::Hangul, "<HANGUL>"),
            (TokenKind::Emoji, "<EMOJI>"),
            (TokenKind::SoutheastAsian, "<SOUTHEAST_ASIAN>"),
            (TokenKind::Keyword, "keyword"),
            (TokenKind::Synonym, "SYNONYM"),
            (TokenKind::Url, "<URL>"),
            (TokenKind::Email, "<EMAIL>"),
            (TokenKind::Acronym, "<ACRONYM>"),
            (TokenKind::Host, "<HOST>"),
            (TokenKind::Unknown, "unknown"),
        ];
        for (kind, name) in expected {
            assert_eq!(kind.as_str(), name);
            assert_eq!(kind.to_string(), name);
        }
    }

    #[test]
    fn token_ref_helpers_and_owned_round_trip() {
        let tok = TokenRef {
            text: "ny",
            start_utf16: 4,
            end_utf16: 12,
            pos_inc: 0,
            pos_len: 2,
            kind: TokenKind::Synonym,
        };
        assert_eq!(tok.utf16_len(), 8);
        assert!(tok.is_stacked());
        assert!(tok.is_multi_position());

        let owned = tok.to_owned_token();
        assert_eq!(owned.as_ref(), tok);
        assert_eq!(owned.text, "ny");

        let standard = TokenRef {
            text: "hello",
            start_utf16: 0,
            end_utf16: 5,
            pos_inc: 1,
            pos_len: 1,
            kind: TokenKind::Word,
        };
        assert_eq!(standard.utf16_len(), 5);
        assert!(!standard.is_stacked());
        assert!(!standard.is_multi_position());
    }

    #[test]
    fn token_stream_helpers_and_dyn_compatibility() {
        let sample = [
            TokenRef {
                text: "new",
                start_utf16: 0,
                end_utf16: 3,
                pos_inc: 1,
                pos_len: 1,
                kind: TokenKind::Alphanum,
            },
            TokenRef {
                text: "ny",
                start_utf16: 0,
                end_utf16: 8,
                pos_inc: 0,
                pos_len: 2,
                kind: TokenKind::Synonym,
            },
        ];

        let mut s1 = SliceStream {
            tokens: &sample,
            index: 0,
        };
        let collected = s1.collect_owned();
        assert_eq!(collected.len(), 2);
        assert_eq!(collected[0].as_ref(), sample[0]);
        assert_eq!(collected[1].as_ref(), sample[1]);

        let mut s2 = SliceStream {
            tokens: &sample,
            index: 0,
        };
        let mut seen = Vec::new();
        s2.for_each_token(|tok| seen.push(tok.text.to_owned()));
        assert_eq!(seen, vec!["new", "ny"]);

        let mut s3 = SliceStream {
            tokens: &sample,
            index: 0,
        };
        assert_eq!(s3.count_tokens(), 2);

        let mut boxed: Box<dyn TokenStream> = Box::new(SliceStream {
            tokens: &sample,
            index: 0,
        });
        let dyn_ref: &mut dyn TokenStream = &mut boxed;
        let collected_dyn = dyn_ref.collect_owned();
        assert_eq!(collected_dyn.len(), 2);
        assert_eq!(collected_dyn[1].text, "ny");
    }
}
