use super::delete_n;

const PREFIXES: [&str; 7] = [
    "\u{627}\u{644}",
    "\u{648}\u{627}\u{644}",
    "\u{628}\u{627}\u{644}",
    "\u{643}\u{627}\u{644}",
    "\u{641}\u{627}\u{644}",
    "\u{644}\u{644}",
    "\u{648}",
];

const SUFFIXES: [&str; 10] = [
    "\u{647}\u{627}",
    "\u{627}\u{646}",
    "\u{627}\u{62A}",
    "\u{648}\u{646}",
    "\u{64A}\u{646}",
    "\u{64A}\u{647}",
    "\u{64A}\u{629}",
    "\u{647}",
    "\u{629}",
    "\u{64A}",
];

/// Arabic light stemmer: strips one definite-article style prefix, then every matching suffix.
pub fn arabic_stem(s: &mut [char], mut len: usize) -> usize {
    for prefix in PREFIXES {
        let chars: Vec<char> = prefix.chars().collect();
        // The one letter prefix needs at least four characters, the others two more than themselves.
        let too_short = (chars.len() == 1 && len < 4) || len < chars.len() + 2;
        let ok = !too_short && s[..chars.len()] == chars[..];
        if ok {
            len = delete_n(s, 0, len, chars.len());
            break;
        }
    }
    for suffix in SUFFIXES {
        let chars: Vec<char> = suffix.chars().collect();
        if len >= chars.len() + 2 && s[len - chars.len()..len] == chars[..] {
            len -= chars.len();
        }
    }
    len
}

const PERSIAN_SUFFIXES: [&str; 8] = [
    "\u{627}\u{62A}",
    "\u{627}\u{646}",
    "\u{62A}\u{631}\u{64A}\u{646}",
    "\u{62A}\u{631}",
    "\u{64A}\u{64A}",
    "\u{64A}",
    "\u{647}\u{627}",
    "\u{200C}",
];

/// Persian light stemmer: drops the plural and comparative endings.
pub fn persian_stem(s: &mut [char], mut len: usize) -> usize {
    for suffix in PERSIAN_SUFFIXES {
        let chars: Vec<char> = suffix.chars().collect();
        if len >= chars.len() + 2 && s[len - chars.len()..len] == chars[..] {
            len = delete_n(s, len - chars.len(), len, chars.len());
        }
    }
    len
}
