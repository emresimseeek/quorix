//! Stemming token filters: `porter_stem`, `kstem`, `stemmer`, and `stemmer_override`.
//!
//! All stemmers honor `is_keyword` (`KeywordAttribute`) and pass keyword-marked tokens through
//! unmodified.

use hashbrown::HashMap;
use quorix_common::{QuorixError, QuorixResult};

use crate::filters::snowball::{SnowballLanguage, SnowballStemmerFilter};
use crate::pipeline::{TokenEmitter, TokenFilter};
use crate::token::TokenRef;

// ---------------------------------------------------------------------------
// Classic Porter1 stemmer (`porter_stem`)
// ---------------------------------------------------------------------------

/// Classic Porter1 English stemming token filter (`porter_stem`).
#[derive(Debug, Default, Clone, Copy)]
pub struct PorterStemFilter;

impl PorterStemFilter {
    /// Creates a new [`PorterStemFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Stems a single lowercase ASCII English word using the Porter1 algorithm.
    #[must_use]
    pub fn stem(word: &str) -> String {
        porter1_stem(word)
    }
}

impl TokenFilter for PorterStemFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let stemmed = porter1_stem(token.text);
        if stemmed == token.text {
            out.emit(token);
        } else {
            out.emit_with_text(token, &stemmed);
        }
    }

    fn apply_with_keyword(
        &self,
        token: TokenRef<'_>,
        is_keyword: bool,
        out: &mut TokenEmitter<'_>,
    ) {
        if is_keyword {
            out.emit_with_keyword(token, true);
            return;
        }
        self.apply(token, out);
    }
}

fn is_consonant(b: &[u8], i: usize) -> bool {
    match b[i] {
        b'a' | b'e' | b'i' | b'o' | b'u' => false,
        b'y' => i == 0 || !is_consonant(b, i - 1),
        _ => true,
    }
}

fn measure(b: &[u8]) -> usize {
    let mut m = 0usize;
    let mut i = 0usize;
    let n = b.len();
    while i < n && is_consonant(b, i) {
        i += 1;
    }
    while i < n {
        while i < n && !is_consonant(b, i) {
            i += 1;
        }
        if i >= n {
            break;
        }
        m += 1;
        while i < n && is_consonant(b, i) {
            i += 1;
        }
    }
    m
}

fn has_vowel(b: &[u8]) -> bool {
    (0..b.len()).any(|i| !is_consonant(b, i))
}

fn ends_double_consonant(b: &[u8]) -> bool {
    let n = b.len();
    n >= 2 && b[n - 1] == b[n - 2] && is_consonant(b, n - 1)
}

fn ends_cvc(b: &[u8]) -> bool {
    let n = b.len();
    n >= 3
        && is_consonant(b, n - 1)
        && !is_consonant(b, n - 2)
        && is_consonant(b, n - 3)
        && !matches!(b[n - 1], b'w' | b'x' | b'y')
}

fn replace_suffix_if<F>(w: &mut Vec<u8>, suffix: &[u8], rep: &[u8], cond: F) -> bool
where
    F: FnOnce(&[u8]) -> bool,
{
    if w.ends_with(suffix) {
        let stem_len = w.len() - suffix.len();
        if cond(&w[..stem_len]) {
            w.truncate(stem_len);
            w.extend_from_slice(rep);
            return true;
        }
    }
    false
}

fn porter1_stem(word: &str) -> String {
    if word.len() <= 2 || word.chars().any(char::is_uppercase) {
        return word.to_owned();
    }
    let mut w = word.as_bytes().to_vec();

    // Step 1a
    if w.ends_with(b"sses") || w.ends_with(b"ies") {
        w.truncate(w.len() - 2);
    } else if w.ends_with(b"ss") {
        // leave unchanged
    } else if w.ends_with(b"s") {
        w.pop();
    }

    // Step 1b
    let mut step1b_extra = false;
    if w.ends_with(b"eed") {
        let stem_len = w.len() - 3;
        if measure(&w[..stem_len]) > 0 {
            w.pop();
        }
    } else if replace_suffix_if(&mut w, b"ed", b"", has_vowel)
        || replace_suffix_if(&mut w, b"ing", b"", has_vowel)
    {
        step1b_extra = true;
    }
    if step1b_extra {
        if w.ends_with(b"at") || w.ends_with(b"bl") || w.ends_with(b"iz") {
            w.push(b'e');
        } else if ends_double_consonant(&w) && !matches!(w[w.len() - 1], b'l' | b's' | b'z') {
            w.pop();
        } else if measure(&w) == 1 && ends_cvc(&w) {
            w.push(b'e');
        }
    }

    // Step 1c
    if w.ends_with(b"y") && has_vowel(&w[..w.len() - 1]) {
        let last = w.len() - 1;
        w[last] = b'i';
    }

    // Step 2
    let step2: &[(&[u8], &[u8])] = &[
        (b"ational", b"ate"),
        (b"tional", b"tion"),
        (b"enci", b"ence"),
        (b"anci", b"ance"),
        (b"izer", b"ize"),
        (b"bli", b"ble"),
        (b"alli", b"al"),
        (b"entli", b"ent"),
        (b"eli", b"e"),
        (b"ousli", b"ous"),
        (b"ization", b"ize"),
        (b"ation", b"ate"),
        (b"ator", b"ate"),
        (b"alism", b"al"),
        (b"iveness", b"ive"),
        (b"fulness", b"ful"),
        (b"ousness", b"ous"),
        (b"aliti", b"al"),
        (b"iviti", b"ive"),
        (b"biliti", b"ble"),
        (b"logi", b"log"),
    ];
    for &(suf, rep) in step2 {
        if w.ends_with(suf) {
            let stem_len = w.len() - suf.len();
            if measure(&w[..stem_len]) > 0 {
                w.truncate(stem_len);
                w.extend_from_slice(rep);
            }
            break;
        }
    }

    // Step 3
    let step3: &[(&[u8], &[u8])] = &[
        (b"icate", b"ic"),
        (b"ative", b""),
        (b"alize", b"al"),
        (b"iciti", b"ic"),
        (b"ical", b"ic"),
        (b"ful", b""),
        (b"ness", b""),
    ];
    for &(suf, rep) in step3 {
        if w.ends_with(suf) {
            let stem_len = w.len() - suf.len();
            if measure(&w[..stem_len]) > 0 {
                w.truncate(stem_len);
                w.extend_from_slice(rep);
            }
            break;
        }
    }

    // Step 4
    let step4: &[&[u8]] = &[
        b"al", b"ance", b"ence", b"er", b"ic", b"able", b"ible", b"ant", b"ement", b"ment", b"ent",
        b"ion", b"ou", b"ism", b"ate", b"iti", b"ous", b"ive", b"ize",
    ];
    for &suf in step4 {
        if w.ends_with(suf) {
            let stem_len = w.len() - suf.len();
            if suf == b"ion" {
                if measure(&w[..stem_len]) > 1
                    && stem_len > 0
                    && matches!(w[stem_len - 1], b's' | b't')
                {
                    w.truncate(stem_len);
                }
            } else if measure(&w[..stem_len]) > 1 {
                w.truncate(stem_len);
            }
            break;
        }
    }

    // Step 5a
    if w.ends_with(b"e") {
        let stem_len = w.len() - 1;
        let m = measure(&w[..stem_len]);
        if m > 1 || (m == 1 && !ends_cvc(&w[..stem_len])) {
            w.pop();
        }
    }
    // Step 5b
    if measure(&w) > 1 && ends_double_consonant(&w) && w.ends_with(b"l") {
        w.pop();
    }

    String::from_utf8(w).unwrap_or_else(|_| word.to_owned())
}

// ---------------------------------------------------------------------------
// Krovetz English stemmer (`kstem`)
// ---------------------------------------------------------------------------

/// Krovetz English stemmer (`kstem`) — lighter, dictionary-aware morphological stemmer that
/// favors valid English root words (e.g., `plurals`, `ed`/`ing`, `ize`/`ation` normalizations).
#[derive(Debug, Default, Clone, Copy)]
pub struct KStemFilter;

impl KStemFilter {
    /// Creates a new [`KStemFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Stems a single lowercase English word using Krovetz rules.
    #[must_use]
    pub fn stem(word: &str) -> String {
        kstem_word(word)
    }
}

impl TokenFilter for KStemFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let stemmed = kstem_word(token.text);
        if stemmed == token.text {
            out.emit(token);
        } else {
            out.emit_with_text(token, &stemmed);
        }
    }

    fn apply_with_keyword(
        &self,
        token: TokenRef<'_>,
        is_keyword: bool,
        out: &mut TokenEmitter<'_>,
    ) {
        if is_keyword {
            out.emit_with_keyword(token, true);
            return;
        }
        self.apply(token, out);
    }
}

fn kstem_word(word: &str) -> String {
    if word.len() <= 2 || !word.is_ascii() || !word.bytes().all(|b| b.is_ascii_lowercase()) {
        return word.to_owned();
    }

    // Common exceptions / irregular forms preserved or mapped directly.
    match word {
        "is" | "was" | "were" | "are" | "been" | "being" => return "be".to_owned(),
        "news" | "series" | "species" | "physics" | "mathematics" | "politics" | "canvas"
        | "atlas" | "alias" | "status" | "bonus" | "focus" | "campus" | "virus" | "gas" => {
            return word.to_owned();
        }
        "children" => return "child".to_owned(),
        "men" => return "man".to_owned(),
        "women" => return "woman".to_owned(),
        "mice" => return "mouse".to_owned(),
        "feet" => return "foot".to_owned(),
        "teeth" => return "tooth".to_owned(),
        "geese" => return "goose".to_owned(),
        "people" => return word.to_owned(),
        _ => {}
    }

    let mut w = word.to_owned();

    // Plurals
    if w.ends_with("ies") && w.len() > 4 {
        w.truncate(w.len() - 3);
        w.push('y');
    } else if w.ends_with("sses")
        || w.ends_with("shes")
        || w.ends_with("ches")
        || w.ends_with("xes")
    {
        w.truncate(w.len() - 2);
    } else if w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is") {
        w.pop();
    }

    // Past tense (-ed)
    if let Some(stem) = w.strip_suffix("ied") {
        if stem.len() >= 2 {
            w = format!("{stem}y");
        }
    } else if let Some(stem) = w.strip_suffix("ed")
        && stem.len() >= 3
        && has_vowel(stem.as_bytes())
    {
        let mut s = stem.to_owned();
        if s.len() >= 3
            && ends_double_consonant(s.as_bytes())
            && !s.ends_with("ll")
            && !s.ends_with("ss")
            && !s.ends_with("zz")
        {
            s.pop();
        } else if measure(s.as_bytes()) == 1 && ends_cvc(s.as_bytes()) {
            s.push('e');
        }
        w = s;
    }

    // Present participle (-ing)
    if let Some(stem) = w.strip_suffix("ing")
        && stem.len() >= 3
        && has_vowel(stem.as_bytes())
    {
        let mut s = stem.to_owned();
        if s.len() >= 3
            && ends_double_consonant(s.as_bytes())
            && !s.ends_with("ll")
            && !s.ends_with("ss")
            && !s.ends_with("zz")
        {
            s.pop();
        } else if s.ends_with("at")
            || s.ends_with("bl")
            || s.ends_with("iz")
            || (measure(s.as_bytes()) == 1 && ends_cvc(s.as_bytes()))
        {
            s.push('e');
        }
        w = s;
    }

    // Light derivational suffixes typical of Krovetz
    let derivational: &[(&str, &str)] = &[
        ("ational", "ate"),
        ("ization", "ize"),
        ("ation", "ate"),
        ("iness", "y"),
        ("ment", ""),
        ("ness", ""),
        ("able", ""),
        ("ible", ""),
    ];
    for &(suf, rep) in derivational {
        if let Some(stem) = w.strip_suffix(suf)
            && stem.len() >= 3
        {
            w = format!("{stem}{rep}");
            break;
        }
    }

    w
}

// ---------------------------------------------------------------------------
// Generic `stemmer` dispatcher (`language` / `name`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum StemmerBackend {
    Snowball(SnowballStemmerFilter),
    Porter1,
    PossessiveEnglish,
    LightEnglish,
    MinimalEnglish,
    LightSimple(LightStemmerKind),
}

#[derive(Debug, Clone, Copy)]
enum LightStemmerKind {
    German,
    French,
    Spanish,
    Italian,
    Portuguese,
    Brazilian,
    Russian,
    Swedish,
    Norwegian,
    Finnish,
    Hungarian,
    Indonesian,
    MinimalGerman,
    MinimalFrench,
    MinimalPortuguese,
    Lovins,
    Armenian,
    Basque,
    Bengali,
    Bulgarian,
    Catalan,
    Czech,
    Estonian,
    Galician,
    Hindi,
    Irish,
    Latvian,
    Lithuanian,
    Sorani,
}

/// OpenSearch `stemmer` token filter dispatching across 38+ named languages and stemmer variants.
#[derive(Debug, Clone)]
pub struct StemmerFilter {
    name: String,
    backend: StemmerBackend,
}

impl StemmerFilter {
    /// Parses an OpenSearch `stemmer` `language`/`name` string.
    pub fn from_language(name: &str) -> QuorixResult<Self> {
        let lower = name.to_ascii_lowercase();
        let backend = match lower.as_str() {
            "english" | "porter2" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::English))
            }
            "porter" | "porter1" => StemmerBackend::Porter1,
            "possessive_english" => StemmerBackend::PossessiveEnglish,
            "light_english" => StemmerBackend::LightEnglish,
            "minimal_english" => StemmerBackend::MinimalEnglish,
            "lovins" => StemmerBackend::LightSimple(LightStemmerKind::Lovins),
            "turkish" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Turkish))
            }
            "german" | "german2" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::German))
            }
            "light_german" => StemmerBackend::LightSimple(LightStemmerKind::German),
            "minimal_german" => StemmerBackend::LightSimple(LightStemmerKind::MinimalGerman),
            "french" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::French))
            }
            "light_french" => StemmerBackend::LightSimple(LightStemmerKind::French),
            "minimal_french" => StemmerBackend::LightSimple(LightStemmerKind::MinimalFrench),
            "spanish" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Spanish))
            }
            "light_spanish" => StemmerBackend::LightSimple(LightStemmerKind::Spanish),
            "italian" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Italian))
            }
            "light_italian" => StemmerBackend::LightSimple(LightStemmerKind::Italian),
            "portuguese" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Portuguese))
            }
            "light_portuguese" => StemmerBackend::LightSimple(LightStemmerKind::Portuguese),
            "minimal_portuguese" => {
                StemmerBackend::LightSimple(LightStemmerKind::MinimalPortuguese)
            }
            "dutch" | "dutch_kp" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Dutch))
            }
            "russian" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Russian))
            }
            "light_russian" => StemmerBackend::LightSimple(LightStemmerKind::Russian),
            "arabic" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Arabic))
            }
            "swedish" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Swedish))
            }
            "light_swedish" => StemmerBackend::LightSimple(LightStemmerKind::Swedish),
            "norwegian" | "norwegian_minimal" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Norwegian))
            }
            "light_norwegian" => StemmerBackend::LightSimple(LightStemmerKind::Norwegian),
            "danish" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Danish))
            }
            "finnish" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Finnish))
            }
            "light_finnish" => StemmerBackend::LightSimple(LightStemmerKind::Finnish),
            "hungarian" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Hungarian))
            }
            "light_hungarian" => StemmerBackend::LightSimple(LightStemmerKind::Hungarian),
            "romanian" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Romanian))
            }
            "greek" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Greek))
            }
            "tamil" => {
                StemmerBackend::Snowball(SnowballStemmerFilter::new(SnowballLanguage::Tamil))
            }
            "indonesian" => StemmerBackend::LightSimple(LightStemmerKind::Indonesian),
            "armenian" => StemmerBackend::LightSimple(LightStemmerKind::Armenian),
            "basque" => StemmerBackend::LightSimple(LightStemmerKind::Basque),
            "bengali" => StemmerBackend::LightSimple(LightStemmerKind::Bengali),
            "brazilian" => StemmerBackend::LightSimple(LightStemmerKind::Brazilian),
            "bulgarian" => StemmerBackend::LightSimple(LightStemmerKind::Bulgarian),
            "catalan" | "light_catalan" => StemmerBackend::LightSimple(LightStemmerKind::Catalan),
            "czech" => StemmerBackend::LightSimple(LightStemmerKind::Czech),
            "estonian" => StemmerBackend::LightSimple(LightStemmerKind::Estonian),
            "galician" => StemmerBackend::LightSimple(LightStemmerKind::Galician),
            "hindi" => StemmerBackend::LightSimple(LightStemmerKind::Hindi),
            "irish" => StemmerBackend::LightSimple(LightStemmerKind::Irish),
            "latvian" => StemmerBackend::LightSimple(LightStemmerKind::Latvian),
            "lithuanian" => StemmerBackend::LightSimple(LightStemmerKind::Lithuanian),
            "sorani" => StemmerBackend::LightSimple(LightStemmerKind::Sorani),
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unknown stemmer language [{other}]"),
                });
            }
        };
        Ok(Self {
            name: lower,
            backend,
        })
    }

    /// Returns the configured stemmer language name.
    #[must_use]
    pub fn language(&self) -> &str {
        &self.name
    }
}

fn stem_possessive_english(s: &str) -> &str {
    s.strip_suffix("'s")
        .or_else(|| s.strip_suffix("'S"))
        .or_else(|| s.strip_suffix("’s"))
        .or_else(|| s.strip_suffix("’S"))
        .or_else(|| s.strip_suffix('\''))
        .or_else(|| s.strip_suffix('’'))
        .unwrap_or(s)
}

fn stem_minimal_english(s: &str) -> String {
    if s.len() <= 3 {
        return s.to_owned();
    }
    if let Some(stripped) = s.strip_suffix('s') {
        if s.ends_with("ss") || s.ends_with("us") || s.ends_with("is") {
            return s.to_owned();
        }
        if let Some(stem) = s.strip_suffix("ies")
            && stem.len() > 1
        {
            return format!("{stem}y");
        }
        if s.ends_with("oes") || s.ends_with("xes") || s.ends_with("shes") || s.ends_with("ches") {
            return s[..s.len() - 2].to_owned();
        }
        return stripped.to_owned();
    }
    s.to_owned()
}

fn stem_light_english(s: &str) -> String {
    let mut w = stem_minimal_english(s);
    if w.len() > 4 {
        if let Some(stem) = w.strip_suffix("ed") {
            if stem.len() >= 3 {
                w = stem.to_owned();
            }
        } else if let Some(stem) = w.strip_suffix("ing")
            && stem.len() >= 3
        {
            w = stem.to_owned();
        }
    }
    w
}

fn stem_suffix_light(s: &str, suffixes: &[&str], min_stem: usize) -> String {
    for &suf in suffixes {
        if let Some(stem) = s.strip_suffix(suf)
            && stem.chars().count() >= min_stem
        {
            return stem.to_owned();
        }
    }
    s.to_owned()
}

fn ends_with_chars(s: &[char], len: usize, suffix: &str) -> bool {
    let suf: Vec<char> = suffix.chars().collect();
    if len < suf.len() {
        return false;
    }
    s[len - suf.len()..len] == suf[..]
}

fn french_light_norm(s: &mut Vec<char>, mut len: usize) -> usize {
    if len > 4 {
        for ch in s.iter_mut().take(len) {
            *ch = match *ch {
                'à' | 'á' | 'â' => 'a',
                'ô' => 'o',
                'è' | 'é' | 'ê' => 'e',
                'ù' | 'û' => 'u',
                'î' => 'i',
                'ç' => 'c',
                other => other,
            };
        }
        if len > 0 {
            let mut ch = s[0];
            let mut i = 1usize;
            while i < len {
                if s[i] == ch && ch.is_alphabetic() {
                    s.remove(i);
                    len -= 1;
                } else {
                    ch = s[i];
                    i += 1;
                }
            }
        }
    }
    if len > 4 && ends_with_chars(s, len, "ie") {
        len -= 2;
    }
    if len > 4 {
        if s[len - 1] == 'r' {
            len -= 1;
        }
        if s[len - 1] == 'e' {
            len -= 1;
        }
        if s[len - 1] == 'e' {
            len -= 1;
        }
        if len >= 2 && s[len - 1] == s[len - 2] && s[len - 1].is_alphabetic() {
            len -= 1;
        }
    }
    len
}

fn french_light_stem(word: &str) -> String {
    let mut s: Vec<char> = word.chars().collect();
    let mut len = s.len();
    if len > 5 && s[len - 1] == 'x' {
        if s[len - 3] == 'a' && s[len - 2] == 'u' && s[len - 4] != 'e' {
            s[len - 2] = 'l';
        }
        len -= 1;
    }
    if len > 3 && s[len - 1] == 'x' {
        len -= 1;
    }
    if len > 3 && s[len - 1] == 's' {
        len -= 1;
    }
    if len > 9 && ends_with_chars(&s, len, "issement") {
        len -= 6;
        s[len - 1] = 'r';
        len = french_light_norm(&mut s, len);
    } else if len > 8 && ends_with_chars(&s, len, "issant") {
        len -= 4;
        s[len - 1] = 'r';
        len = french_light_norm(&mut s, len);
    } else if len > 6 && ends_with_chars(&s, len, "ement") {
        len -= 4;
        if len > 3 && ends_with_chars(&s, len, "ive") {
            len -= 1;
            s[len - 1] = 'f';
        }
        len = french_light_norm(&mut s, len);
    } else if len > 11 && ends_with_chars(&s, len, "ficatrice") {
        len -= 5;
        s[len - 2] = 'e';
        s[len - 1] = 'r';
        len = french_light_norm(&mut s, len);
    } else if len > 10 && ends_with_chars(&s, len, "ficateur") {
        len -= 4;
        s[len - 2] = 'e';
        s[len - 1] = 'r';
        len = french_light_norm(&mut s, len);
    } else if len > 9 && ends_with_chars(&s, len, "catrice") {
        len -= 3;
        s[len - 4] = 'q';
        s[len - 3] = 'u';
        s[len - 2] = 'e';
        len = french_light_norm(&mut s, len);
    } else if len > 8 && ends_with_chars(&s, len, "cateur") {
        len -= 2;
        s[len - 4] = 'q';
        s[len - 3] = 'u';
        s[len - 2] = 'e';
        s[len - 1] = 'r';
        len = french_light_norm(&mut s, len);
    } else if len > 8 && ends_with_chars(&s, len, "atrice") {
        len -= 4;
        s[len - 2] = 'e';
        s[len - 1] = 'r';
        len = french_light_norm(&mut s, len);
    } else if len > 7 && ends_with_chars(&s, len, "ateur") {
        len -= 3;
        s[len - 2] = 'e';
        s[len - 1] = 'r';
        len = french_light_norm(&mut s, len);
    } else {
        if len > 6 && ends_with_chars(&s, len, "trice") {
            len -= 1;
            s[len - 3] = 'e';
            s[len - 2] = 'u';
            s[len - 1] = 'r';
        }
        if len > 5 && ends_with_chars(&s, len, "ième") {
            len = french_light_norm(&mut s, len - 4);
        } else if len > 7 && ends_with_chars(&s, len, "teuse") {
            len -= 2;
            s[len - 1] = 'r';
            len = french_light_norm(&mut s, len);
        } else if len > 6 && ends_with_chars(&s, len, "teur") {
            len -= 1;
            s[len - 1] = 'r';
            len = french_light_norm(&mut s, len);
        } else if len > 5 && ends_with_chars(&s, len, "euse") {
            len = french_light_norm(&mut s, len - 2);
        } else if len > 8 && ends_with_chars(&s, len, "ère") {
            len -= 1;
            s[len - 2] = 'e';
            len = french_light_norm(&mut s, len);
        } else if len > 7 && ends_with_chars(&s, len, "ive") {
            len -= 1;
            s[len - 1] = 'f';
            len = french_light_norm(&mut s, len);
        } else if len > 4
            && (ends_with_chars(&s, len, "folle") || ends_with_chars(&s, len, "molle"))
        {
            len -= 2;
            s[len - 1] = 'u';
            len = french_light_norm(&mut s, len);
        } else if len > 9 && ends_with_chars(&s, len, "nnelle") {
            len = french_light_norm(&mut s, len - 5);
        } else if len > 9 && ends_with_chars(&s, len, "nnel") {
            len = french_light_norm(&mut s, len - 3);
        } else {
            if len > 4 && ends_with_chars(&s, len, "ète") {
                len -= 1;
                s[len - 2] = 'e';
            }
            if len > 8 && ends_with_chars(&s, len, "ique") {
                len -= 4;
            }
            if (len > 8 && ends_with_chars(&s, len, "esse"))
                || (len > 7 && ends_with_chars(&s, len, "inage"))
            {
                len = french_light_norm(&mut s, len - 3);
            } else if len > 9 && ends_with_chars(&s, len, "isation") {
                len -= 7;
                if len > 5 && ends_with_chars(&s, len, "ual") {
                    s[len - 2] = 'e';
                }
                len = french_light_norm(&mut s, len);
            } else if len > 9 && ends_with_chars(&s, len, "isateur") {
                len = french_light_norm(&mut s, len - 7);
            } else if len > 8
                && (ends_with_chars(&s, len, "ation") || ends_with_chars(&s, len, "ition"))
            {
                len = french_light_norm(&mut s, len - 5);
            } else {
                len = french_light_norm(&mut s, len);
            }
        }
    }
    s.truncate(len);
    s.into_iter().collect()
}

fn german_st_ending(ch: char) -> bool {
    matches!(
        ch,
        'b' | 'd' | 'f' | 'g' | 'h' | 'k' | 'l' | 'm' | 'n' | 't'
    )
}

fn german_light_step1(s: &[char], len: usize) -> usize {
    if len > 5 && s[len - 3] == 'e' && s[len - 2] == 'r' && s[len - 1] == 'n' {
        return len - 3;
    }
    if len > 4 && s[len - 2] == 'e' && matches!(s[len - 1], 'm' | 'n' | 'r' | 's') {
        return len - 2;
    }
    if len > 3 && s[len - 1] == 'e' {
        return len - 1;
    }
    if len > 3 && s[len - 1] == 's' && german_st_ending(s[len - 2]) {
        return len - 1;
    }
    len
}

fn german_light_step2(s: &[char], len: usize) -> usize {
    if len > 5 && s[len - 3] == 'e' && s[len - 2] == 's' && s[len - 1] == 't' {
        return len - 3;
    }
    if len > 4 && s[len - 2] == 'e' && matches!(s[len - 1], 'r' | 'n') {
        return len - 2;
    }
    if len > 4 && s[len - 2] == 's' && s[len - 1] == 't' && german_st_ending(s[len - 3]) {
        return len - 2;
    }
    len
}

fn german_light_stem(word: &str) -> String {
    let mut s: Vec<char> = word.chars().collect();
    for ch in &mut s {
        *ch = match *ch {
            'ä' | 'à' | 'á' | 'â' => 'a',
            'ö' | 'ò' | 'ó' | 'ô' => 'o',
            'ï' | 'ì' | 'í' | 'î' => 'i',
            'ü' | 'ù' | 'ú' | 'û' => 'u',
            other => other,
        };
    }
    let len = german_light_step1(&s, s.len());
    let len = german_light_step2(&s, len);
    s.truncate(len);
    s.into_iter().collect()
}

impl TokenFilter for StemmerFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        match &self.backend {
            StemmerBackend::Snowball(sb) => sb.apply(token, out),
            StemmerBackend::Porter1 => {
                let s = porter1_stem(token.text);
                if s == token.text {
                    out.emit(token);
                } else {
                    out.emit_with_text(token, &s);
                }
            }
            StemmerBackend::PossessiveEnglish => {
                let s = stem_possessive_english(token.text);
                if s == token.text {
                    out.emit(token);
                } else {
                    out.emit_with_text(token, s);
                }
            }
            StemmerBackend::LightEnglish => {
                let s = stem_light_english(token.text);
                if s == token.text {
                    out.emit(token);
                } else {
                    out.emit_with_text(token, &s);
                }
            }
            StemmerBackend::MinimalEnglish => {
                let s = stem_minimal_english(token.text);
                if s == token.text {
                    out.emit(token);
                } else {
                    out.emit_with_text(token, &s);
                }
            }
            StemmerBackend::LightSimple(kind) => {
                let s = match kind {
                    LightStemmerKind::German => german_light_stem(token.text),
                    LightStemmerKind::MinimalGerman => {
                        stem_suffix_light(token.text, &["en", "er", "es", "e", "n", "s"], 3)
                    }
                    LightStemmerKind::French => french_light_stem(token.text),
                    LightStemmerKind::MinimalFrench => {
                        stem_suffix_light(token.text, &["s", "x"], 4)
                    }
                    LightStemmerKind::Spanish => {
                        stem_suffix_light(token.text, &["es", "s", "o", "a"], 3)
                    }
                    LightStemmerKind::Italian => {
                        stem_suffix_light(token.text, &["a", "e", "i", "o"], 3)
                    }
                    LightStemmerKind::Portuguese => {
                        stem_suffix_light(token.text, &["ões", "ais", "es", "s", "a", "o"], 3)
                    }
                    LightStemmerKind::MinimalPortuguese => {
                        stem_suffix_light(token.text, &["es", "s"], 3)
                    }
                    LightStemmerKind::Russian => stem_suffix_light(
                        token.text,
                        &[
                            "ами", "ями", "ов", "ев", "ам", "ям", "а", "я", "ы", "и", "е", "о",
                            "у", "ю",
                        ],
                        3,
                    ),
                    LightStemmerKind::Swedish => stem_suffix_light(
                        token.text,
                        &["arna", "erna", "orna", "ar", "er", "or", "en", "et", "s"],
                        3,
                    ),
                    LightStemmerKind::Norwegian => stem_suffix_light(
                        token.text,
                        &["ene", "ane", "en", "et", "er", "ar", "a", "e", "s"],
                        3,
                    ),
                    LightStemmerKind::Finnish => stem_suffix_light(
                        token.text,
                        &["ssa", "ssä", "sta", "stä", "lla", "llä", "t", "n"],
                        3,
                    ),
                    LightStemmerKind::Hungarian => stem_suffix_light(
                        token.text,
                        &["ok", "ek", "ök", "ak", "ban", "ben", "k"],
                        3,
                    ),
                    LightStemmerKind::Indonesian => {
                        let t = token
                            .text
                            .strip_prefix("meng")
                            .or_else(|| token.text.strip_prefix("ber"))
                            .unwrap_or(token.text);
                        stem_suffix_light(t, &["kan", "an", "lah", "kah", "pun", "nya"], 3)
                    }
                    LightStemmerKind::Armenian => stem_suffix_light(
                        token.text,
                        &["ների", "ներ", "ում", "ից", "ով", "ի", "ը", "ն"],
                        3,
                    ),
                    LightStemmerKind::Basque => stem_suffix_light(
                        token.text,
                        &["etan", "eko", "era", "etik", "ak", "ek", "en", "a"],
                        3,
                    ),
                    LightStemmerKind::Bengali => stem_suffix_light(
                        token.text,
                        &["গুলো", "দের", "ের", "কে", "তে", "র", "ে", "া"],
                        3,
                    ),
                    LightStemmerKind::Brazilian => stem_suffix_light(
                        token.text,
                        &["amentos", "imentos", "ção", "ções", "es", "s", "a", "o"],
                        3,
                    ),
                    LightStemmerKind::Bulgarian => stem_suffix_light(
                        token.text,
                        &["ите", "ове", "ете", "та", "то", "и", "а", "е"],
                        3,
                    ),
                    LightStemmerKind::Catalan => {
                        stem_suffix_light(token.text, &["es", "os", "s", "a", "e", "o"], 3)
                    }
                    LightStemmerKind::Czech => stem_suffix_light(
                        token.text,
                        &[
                            "ami", "emi", "ové", "ech", "ich", "ou", "y", "a", "e", "i", "u",
                        ],
                        3,
                    ),
                    LightStemmerKind::Estonian => stem_suffix_light(
                        token.text,
                        &[
                            "tele", "tes", "test", "dest", "sid", "de", "ga", "st", "d", "s",
                        ],
                        3,
                    ),
                    LightStemmerKind::Galician => {
                        stem_suffix_light(token.text, &["ción", "óns", "es", "os", "as", "s"], 3)
                    }
                    LightStemmerKind::Hindi => stem_suffix_light(
                        token.text,
                        &["ियाँ", "ियों", "ियां", "ों", "ा", "े", "ी", "ि", "ो"],
                        2,
                    ),
                    LightStemmerKind::Irish => {
                        stem_suffix_light(token.text, &["anna", "acha", "í", "a", "e"], 3)
                    }
                    LightStemmerKind::Latvian => stem_suffix_light(
                        token.text,
                        &[
                            "iem", "ām", "ēs", "is", "us", "as", "es", "s", "a", "e", "i",
                        ],
                        3,
                    ),
                    LightStemmerKind::Lithuanian => stem_suffix_light(
                        token.text,
                        &[
                            "uose", "ams", "oms", "ius", "as", "is", "os", "us", "s", "a", "e",
                        ],
                        3,
                    ),
                    LightStemmerKind::Sorani => {
                        stem_suffix_light(token.text, &["ەکان", "ان", "ەوە", "ی", "ە"], 3)
                    }
                    LightStemmerKind::Lovins => porter1_stem(token.text),
                };
                if s == token.text {
                    out.emit(token);
                } else {
                    out.emit_with_text(token, &s);
                }
            }
        }
    }

    fn apply_with_keyword(
        &self,
        token: TokenRef<'_>,
        is_keyword: bool,
        out: &mut TokenEmitter<'_>,
    ) {
        if is_keyword {
            out.emit_with_keyword(token, true);
            return;
        }
        self.apply(token, out);
    }
}

// ---------------------------------------------------------------------------
// `stemmer_override` token filter
// ---------------------------------------------------------------------------

/// `stemmer_override` token filter overriding stems via `from => to` rules and marking matched
/// tokens with `is_keyword = true` so downstream stemmers leave them untouched.
#[derive(Debug, Clone)]
pub struct StemmerOverrideFilter {
    rules: HashMap<String, String>,
}

impl StemmerOverrideFilter {
    /// Parses `from => to` override rules.
    pub fn from_rules(raw_rules: &[String]) -> QuorixResult<Self> {
        let mut rules = HashMap::with_capacity(raw_rules.len());
        for line in raw_rules {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let (from, to) =
                trimmed
                    .split_once("=>")
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: format!(
                            "invalid stemmer_override rule [{trimmed}], expected 'from => to'"
                        ),
                    })?;
            let from = from.trim();
            let to = to.trim();
            if from.is_empty() || to.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("invalid stemmer_override rule [{trimmed}]"),
                });
            }
            rules.insert(from.to_owned(), to.to_owned());
        }
        Ok(Self { rules })
    }
}

impl TokenFilter for StemmerOverrideFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if let Some(replacement) = self.rules.get(token.text) {
            out.emit_with_text_and_keyword(token, replacement, true);
        } else {
            out.emit(token);
        }
    }
}
