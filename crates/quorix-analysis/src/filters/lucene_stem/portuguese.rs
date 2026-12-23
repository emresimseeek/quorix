//! Portuguese light stemmer, following Lucene 10.6 (`PortugueseLightStemmer`).

use super::ends_with;

/// Stems the word in `s[..len]` and returns its new length.
pub fn portuguese_light_stem(s: &mut [char], len: usize) -> usize {
    if len < 4 {
        return len;
    }
    let mut len = remove_suffix(s, len);
    if len > 3 && s[len - 1] == 'a' {
        len = norm_feminine(s, len);
    }
    if len > 4 && matches!(s[len - 1], 'e' | 'a' | 'o') {
        len -= 1;
    }
    for c in &mut s[..len] {
        *c = match *c {
            'à' | 'á' | 'â' | 'ä' | 'ã' => 'a',
            'ò' | 'ó' | 'ô' | 'ö' | 'õ' => 'o',
            'è' | 'é' | 'ê' | 'ë' => 'e',
            'ù' | 'ú' | 'û' | 'ü' => 'u',
            'ì' | 'í' | 'î' | 'ï' => 'i',
            'ç' => 'c',
            other => other,
        };
    }
    len
}

fn remove_suffix(s: &mut [char], mut len: usize) -> usize {
    if len > 4 && ends_with(s, len, "es") && matches!(s[len - 3], 'r' | 's' | 'l' | 'z') {
        return len - 2;
    }
    if len > 3 && ends_with(s, len, "ns") {
        s[len - 2] = 'm';
        return len - 1;
    }
    if len > 4 && (ends_with(s, len, "eis") || ends_with(s, len, "éis")) {
        s[len - 3] = 'e';
        s[len - 2] = 'l';
        return len - 1;
    }
    if len > 4 && ends_with(s, len, "ais") {
        s[len - 2] = 'l';
        return len - 1;
    }
    if len > 4 && ends_with(s, len, "óis") {
        s[len - 3] = 'o';
        s[len - 2] = 'l';
        return len - 1;
    }
    if len > 4 && ends_with(s, len, "is") {
        s[len - 1] = 'l';
        return len;
    }
    if len > 3 && (ends_with(s, len, "ões") || ends_with(s, len, "ães")) {
        len -= 1;
        s[len - 2] = 'ã';
        s[len - 1] = 'o';
        return len;
    }
    if len > 6 && ends_with(s, len, "mente") {
        return len - 5;
    }
    if len > 3 && s[len - 1] == 's' {
        return len - 1;
    }
    len
}

fn norm_feminine(s: &mut [char], len: usize) -> usize {
    if len > 7
        && (ends_with(s, len, "inha") || ends_with(s, len, "iaca") || ends_with(s, len, "eira"))
    {
        s[len - 1] = 'o';
        return len;
    }
    if len > 6 {
        if ["osa", "ica", "ida", "ada", "iva", "ama"]
            .iter()
            .any(|suffix| ends_with(s, len, suffix))
        {
            s[len - 1] = 'o';
            return len;
        }
        if ends_with(s, len, "ona") {
            s[len - 3] = 'ã';
            s[len - 2] = 'o';
            return len - 1;
        }
        if ends_with(s, len, "ora") {
            return len - 1;
        }
        if ends_with(s, len, "esa") {
            s[len - 3] = 'ê';
            return len - 1;
        }
        if ends_with(s, len, "na") {
            s[len - 1] = 'o';
            return len;
        }
    }
    len
}

/// Replaces the cedilla forms of `s` and `t` with the comma-below forms (Romanian).
pub fn romanian_normalize(s: &mut [char], len: usize) -> usize {
    for c in &mut s[..len] {
        *c = match *c {
            '\u{015E}' => '\u{0218}',
            '\u{015F}' => '\u{0219}',
            '\u{0162}' => '\u{021A}',
            '\u{0163}' => '\u{021B}',
            other => other,
        };
    }
    len
}
