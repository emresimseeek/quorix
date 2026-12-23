//! Light and minimal stemmers of Lucene 10.6 that work on a character buffer.

use super::{delete, ends_with};

/// The character `back` places before the end of `s[..len]` (`1` is the last one), `'\0'` when the
/// word is shorter than that.
#[inline]
fn at(s: &[char], len: usize, back: usize) -> char {
    if back <= len { s[len - back] } else { '\0' }
}

fn fold_accents(s: &mut [char], len: usize, groups: &[(&str, char)]) {
    for ch in &mut s[..len] {
        for (set, target) in groups {
            if set.contains(*ch) {
                *ch = *target;
                break;
            }
        }
    }
}

const ROMANCE_FOLD: &[(&str, char)] = &[
    ("àáâä", 'a'),
    ("òóôö", 'o'),
    ("èéêë", 'e'),
    ("ùúûü", 'u'),
    ("ìíîï", 'i'),
];

/// `light_italian` (`ItalianLightStemmer`).
pub fn italian_light_stem(s: &mut [char], len: usize) -> usize {
    if len < 6 {
        return len;
    }
    fold_accents(s, len, ROMANCE_FOLD);
    let prev = at(s, len, 2);
    match s[len - 1] {
        'e' => {
            if prev == 'i' || prev == 'h' {
                len - 2
            } else {
                len - 1
            }
        }
        'i' => {
            if prev == 'h' || prev == 'i' {
                len - 2
            } else {
                len - 1
            }
        }
        'a' | 'o' => {
            if prev == 'i' {
                len - 2
            } else {
                len - 1
            }
        }
        _ => len,
    }
}

/// `light_spanish` (`SpanishLightStemmer`).
pub fn spanish_light_stem(s: &mut [char], len: usize) -> usize {
    if len < 5 {
        return len;
    }
    fold_accents(s, len, ROMANCE_FOLD);
    match s[len - 1] {
        'o' | 'a' | 'e' => len - 1,
        's' => {
            if at(s, len, 2) == 'e' && at(s, len, 3) == 's' && at(s, len, 4) == 'e' {
                return len - 2;
            }
            if at(s, len, 2) == 'e' && at(s, len, 3) == 'c' {
                s[len - 3] = 'z';
                return len - 2;
            }
            if matches!(at(s, len, 2), 'o' | 'a' | 'e') {
                return len - 2;
            }
            len
        }
        _ => len,
    }
}

/// `minimal_french` (`FrenchMinimalStemmer`).
pub fn french_minimal_stem(s: &mut [char], len: usize) -> usize {
    if len < 6 {
        return len;
    }
    let mut len = len;
    if s[len - 1] == 'x' {
        if s[len - 3] == 'a' && s[len - 2] == 'u' {
            s[len - 2] = 'l';
        }
        return len - 1;
    }
    if s[len - 1] == 's' {
        len -= 1;
    }
    if s[len - 1] == 'r' {
        len -= 1;
    }
    if s[len - 1] == 'e' {
        len -= 1;
    }
    if s[len - 1] == 'é' {
        len -= 1;
    }
    if s[len - 1] == s[len - 2] && s[len - 1].is_alphabetic() {
        len -= 1;
    }
    len
}

/// `minimal_german` (`GermanMinimalStemmer`).
pub fn german_minimal_stem(s: &mut [char], len: usize) -> usize {
    if len < 5 {
        return len;
    }
    for ch in &mut s[..len] {
        *ch = match *ch {
            'ä' => 'a',
            'ö' => 'o',
            'ü' => 'u',
            other => other,
        };
    }
    if len > 6 && s[len - 3] == 'n' && s[len - 2] == 'e' && s[len - 1] == 'n' {
        return len - 3;
    }
    if len > 5 {
        match s[len - 1] {
            'n' if s[len - 2] == 'e' => return len - 2,
            'e' if s[len - 2] == 's' => return len - 2,
            's' if s[len - 2] == 'e' => return len - 2,
            'r' if s[len - 2] == 'e' => return len - 2,
            _ => {}
        }
    }
    match s[len - 1] {
        'n' | 'e' | 's' | 'r' => len - 1,
        _ => len,
    }
}

/// `minimal_english` (`EnglishMinimalStemmer`).
pub fn english_minimal_stem(s: &mut [char], len: usize) -> usize {
    if len < 3 || s[len - 1] != 's' {
        return len;
    }
    match s[len - 2] {
        'u' | 's' => len,
        'e' => {
            if len > 3 && s[len - 3] == 'i' && s[len - 4] != 'a' && s[len - 4] != 'e' {
                s[len - 3] = 'y';
                return len - 2;
            }
            if matches!(s[len - 3], 'i' | 'a' | 'o' | 'e') {
                return len;
            }
            len - 1
        }
        _ => len - 1,
    }
}

/// `possessive_english` (`EnglishPossessiveFilter`).
pub fn english_possessive_stem(s: &mut [char], len: usize) -> usize {
    if len >= 2
        && matches!(s[len - 2], '\'' | '\u{2019}' | '\u{FF07}')
        && matches!(s[len - 1], 's' | 'S')
    {
        len - 2
    } else {
        len
    }
}

/// `light_russian` (`RussianLightStemmer`).
pub fn russian_light_stem(s: &mut [char], len: usize) -> usize {
    let len = russian_remove_case(s, len);
    if len > 3 {
        match s[len - 1] {
            'ь' | 'и' => return len - 1,
            'н' if s[len - 2] == 'н' => return len - 1,
            _ => {}
        }
    }
    len
}

fn russian_remove_case(s: &[char], len: usize) -> usize {
    let any = |list: &[&str]| list.iter().any(|suf| ends_with(s, len, suf));
    if len > 6 && any(&["иями", "оями"]) {
        return len - 4;
    }
    if len > 5
        && any(&[
            "иям", "иях", "оях", "ями", "оям", "оьв", "ами", "его", "ему", "ери", "ими", "ого",
            "ому", "ыми", "оев",
        ])
    {
        return len - 3;
    }
    if len > 4
        && any(&[
            "ая", "яя", "ях", "юю", "ах", "ею", "их", "ия", "ию", "ьв", "ою", "ую", "ям", "ых",
            "ея", "ам", "ем", "ей", "ём", "ев", "ий", "им", "ое", "ой", "ом", "ов", "ые", "ый",
            "ым", "ми",
        ])
    {
        return len - 2;
    }
    if len > 3
        && matches!(
            s[len - 1],
            'а' | 'е' | 'и' | 'о' | 'у' | 'й' | 'ы' | 'я' | 'ь'
        )
    {
        return len - 1;
    }
    len
}

/// `light_swedish` (`SwedishLightStemmer`).
pub fn swedish_light_stem(s: &mut [char], len: usize) -> usize {
    let mut len = len;
    if len > 4 && s[len - 1] == 's' {
        len -= 1;
    }
    let any = |len: usize, list: &[&str]| list.iter().any(|suf| ends_with(s, len, suf));
    if len > 7 && any(len, &["elser", "heten"]) {
        return len - 5;
    }
    if len > 6
        && any(
            len,
            &["arne", "erna", "ande", "else", "aste", "orna", "aren"],
        )
    {
        return len - 4;
    }
    if len > 5 && any(len, &["are", "ast", "het"]) {
        return len - 3;
    }
    if len > 4 && any(len, &["ar", "er", "or", "en", "at", "te", "et"]) {
        return len - 2;
    }
    if len > 3 && matches!(s[len - 1], 't' | 'a' | 'e' | 'n') {
        return len - 1;
    }
    len
}

/// The Bokmål / Nynorsk selection of the Norwegian stemmers.
#[derive(Clone, Copy)]
pub struct NorwegianVariant {
    /// Bokmål rules are active.
    pub bokmaal: bool,
    /// Nynorsk rules are active.
    pub nynorsk: bool,
}

/// `light_norwegian` / `light_nynorsk` (`NorwegianLightStemmer`).
pub fn norwegian_light_stem(s: &mut [char], len: usize, v: NorwegianVariant) -> usize {
    let mut len = len;
    if len > 4 && s[len - 1] == 's' {
        len -= 1;
    }
    let e = |suf: &str| ends_with(s, len, suf);
    if len > 7
        && ((e("heter") && v.bokmaal) || (e("heten") && v.bokmaal) || (e("heita") && v.nynorsk))
    {
        return len - 5;
    }
    if len > 8 && v.nynorsk && (e("heiter") || e("leiken") || e("leikar")) {
        return len - 6;
    }
    if len > 5 && (e("dom") || (e("het") && v.bokmaal)) {
        return len - 3;
    }
    if len > 6 && v.nynorsk && (e("heit") || e("semd") || e("leik")) {
        return len - 4;
    }
    if len > 7 && (e("elser") || e("elsen")) {
        return len - 5;
    }
    if len > 6
        && ((e("ende") && v.bokmaal)
            || (e("ande") && v.nynorsk)
            || e("else")
            || (e("este") && v.bokmaal)
            || (e("aste") && v.nynorsk)
            || (e("eren") && v.bokmaal)
            || (e("aren") && v.nynorsk))
    {
        return len - 4;
    }
    if len > 5
        && ((e("ere") && v.bokmaal)
            || (e("are") && v.nynorsk)
            || (e("est") && v.bokmaal)
            || (e("ast") && v.nynorsk)
            || e("ene")
            || (e("ane") && v.nynorsk))
    {
        return len - 3;
    }
    if len > 4
        && (e("er")
            || e("en")
            || e("et")
            || (e("ar") && v.nynorsk)
            || (e("st") && v.bokmaal)
            || e("te"))
    {
        return len - 2;
    }
    if len > 3 && matches!(s[len - 1], 'a' | 'e' | 'n') {
        return len - 1;
    }
    len
}

/// `minimal_norwegian` / `minimal_nynorsk` (`NorwegianMinimalStemmer`).
pub fn norwegian_minimal_stem(s: &mut [char], len: usize, v: NorwegianVariant) -> usize {
    let mut len = len;
    if len > 4 && s[len - 1] == 's' {
        len -= 1;
    }
    let e = |suf: &str| ends_with(s, len, suf);
    if len > 5 && (e("ene") || (e("ane") && v.nynorsk)) {
        return len - 3;
    }
    if len > 4 && (e("er") || e("en") || e("et") || (e("ar") && v.nynorsk)) {
        return len - 2;
    }
    if len > 3 && matches!(s[len - 1], 'a' | 'e') {
        return len - 1;
    }
    len
}

fn finnish_vowel(ch: char) -> bool {
    matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

fn finnish_step1(s: &[char], len: usize) -> usize {
    if len > 8 {
        if ends_with(s, len, "kin") {
            return finnish_step1(s, len - 3);
        }
        if ends_with(s, len, "ko") {
            return finnish_step1(s, len - 2);
        }
    }
    if len > 11 {
        if ends_with(s, len, "dellinen") {
            return len - 8;
        }
        if ends_with(s, len, "dellisuus") {
            return len - 9;
        }
    }
    len
}

fn finnish_step2(s: &[char], len: usize) -> usize {
    if len > 5 {
        if ends_with(s, len, "lla") || ends_with(s, len, "tse") || ends_with(s, len, "sti") {
            return len - 3;
        }
        if ends_with(s, len, "ni") {
            return len - 2;
        }
        if ends_with(s, len, "aa") {
            return len - 1;
        }
    }
    len
}

fn finnish_step3(s: &mut [char], len: usize) -> usize {
    if len > 8 {
        if ends_with(s, len, "nnen") {
            s[len - 4] = 's';
            return len - 3;
        }
        if ends_with(s, len, "ntena") {
            s[len - 5] = 's';
            return len - 4;
        }
        if ends_with(s, len, "tten") {
            return len - 4;
        }
        if ends_with(s, len, "eiden") {
            return len - 5;
        }
    }
    if len > 6 {
        if ["neen", "niin", "seen", "teen", "inen"]
            .iter()
            .any(|suf| ends_with(s, len, suf))
        {
            return len - 4;
        }
        if s[len - 3] == 'h' && finnish_vowel(s[len - 2]) && s[len - 1] == 'n' {
            return len - 3;
        }
        if ends_with(s, len, "den") {
            s[len - 3] = 's';
            return len - 2;
        }
        if ends_with(s, len, "ksen") {
            s[len - 4] = 's';
            return len - 3;
        }
        if ["ssa", "sta", "lla", "lta", "tta", "ksi", "lle"]
            .iter()
            .any(|suf| ends_with(s, len, suf))
        {
            return len - 3;
        }
    }
    if len > 5 {
        if ends_with(s, len, "na") || ends_with(s, len, "ne") {
            return len - 2;
        }
        if ends_with(s, len, "nei") {
            return len - 3;
        }
    }
    if len > 4 {
        if ends_with(s, len, "ja") || ends_with(s, len, "ta") {
            return len - 2;
        }
        if s[len - 1] == 'a' {
            return len - 1;
        }
        if s[len - 1] == 'n' && finnish_vowel(s[len - 2]) {
            return len - 2;
        }
        if s[len - 1] == 'n' {
            return len - 1;
        }
    }
    len
}

fn finnish_norm1(s: &mut [char], len: usize) -> usize {
    if len > 5 && ends_with(s, len, "hde") {
        s[len - 3] = 'k';
        s[len - 2] = 's';
        s[len - 1] = 'i';
    }
    if len > 4 && (ends_with(s, len, "ei") || ends_with(s, len, "at")) {
        return len - 2;
    }
    if len > 3 && matches!(s[len - 1], 't' | 's' | 'j' | 'e' | 'a' | 'i') {
        return len - 1;
    }
    len
}

fn finnish_norm2(s: &mut [char], len: usize) -> usize {
    let mut len = len;
    if len > 8 && matches!(s[len - 1], 'e' | 'o' | 'u') {
        len -= 1;
    }
    if len > 4 {
        if s[len - 1] == 'i' {
            len -= 1;
        }
        if len > 4 {
            let mut ch = s[0];
            let mut i = 1;
            while i < len {
                if s[i] == ch && matches!(ch, 'k' | 'p' | 't') {
                    len = delete(s, i, len);
                } else {
                    ch = s[i];
                    i += 1;
                }
            }
        }
    }
    len
}

/// `light_finnish` (`FinnishLightStemmer`).
pub fn finnish_light_stem(s: &mut [char], len: usize) -> usize {
    if len < 4 {
        return len;
    }
    for ch in &mut s[..len] {
        *ch = match *ch {
            'ä' | 'å' => 'a',
            'ö' => 'o',
            other => other,
        };
    }
    let len = finnish_step1(s, len);
    let len = finnish_step2(s, len);
    let len = finnish_step3(s, len);
    let len = finnish_norm1(s, len);
    finnish_norm2(s, len)
}

fn hungarian_vowel(ch: char) -> bool {
    matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

fn hungarian_remove_case(s: &[char], len: usize) -> usize {
    let e = |suf: &str| ends_with(s, len, suf);
    if len > 6 && e("kent") {
        return len - 4;
    }
    if len > 5 {
        if [
            "nak", "nek", "val", "vel", "ert", "rol", "ban", "ben", "bol", "nal", "nel", "hoz",
            "hez", "tol",
        ]
        .iter()
        .any(|suf| e(suf))
        {
            return len - 3;
        }
        if (e("al") || e("el")) && !hungarian_vowel(s[len - 3]) && s[len - 3] == s[len - 4] {
            return len - 3;
        }
    }
    if len > 4 {
        if [
            "at", "et", "ot", "va", "ve", "ra", "re", "ba", "be", "ul", "ig",
        ]
        .iter()
        .any(|suf| e(suf))
        {
            return len - 2;
        }
        if (e("on") || e("en")) && !hungarian_vowel(s[len - 3]) {
            return len - 2;
        }
        match s[len - 1] {
            't' | 'n' => return len - 1,
            'a' | 'e' if s[len - 2] == s[len - 3] && !hungarian_vowel(s[len - 2]) => {
                return len - 2;
            }
            _ => {}
        }
    }
    len
}

fn hungarian_remove_possessive(s: &[char], len: usize) -> usize {
    let e = |suf: &str| ends_with(s, len, suf);
    if len > 6 {
        if !hungarian_vowel(s[len - 5]) && (e("atok") || e("otok") || e("etek")) {
            return len - 4;
        }
        if e("itek") || e("itok") {
            return len - 4;
        }
    }
    if len > 5 {
        if !hungarian_vowel(s[len - 4]) && (e("unk") || e("tok") || e("tek")) {
            return len - 3;
        }
        if hungarian_vowel(s[len - 4]) && e("juk") {
            return len - 3;
        }
        if e("ink") {
            return len - 3;
        }
    }
    if len > 4 {
        if !hungarian_vowel(s[len - 3])
            && (e("am") || e("em") || e("om") || e("ad") || e("ed") || e("od") || e("uk"))
        {
            return len - 2;
        }
        if hungarian_vowel(s[len - 3]) && (e("nk") || e("ja") || e("je")) {
            return len - 2;
        }
        if e("im") || e("id") || e("ik") {
            return len - 2;
        }
    }
    if len > 3 {
        match s[len - 1] {
            'a' | 'e' => {
                if !hungarian_vowel(s[len - 2]) {
                    return len - 1;
                }
            }
            'm' | 'd' => {
                if hungarian_vowel(s[len - 2]) {
                    return len - 1;
                }
            }
            'i' => return len - 1,
            _ => {}
        }
    }
    len
}

fn hungarian_remove_plural(s: &[char], len: usize) -> usize {
    if len > 3 && s[len - 1] == 'k' {
        if matches!(s[len - 2], 'a' | 'o' | 'e') && len > 4 {
            return len - 2;
        }
        return len - 1;
    }
    len
}

/// `light_hungarian` (`HungarianLightStemmer`).
pub fn hungarian_light_stem(s: &mut [char], len: usize) -> usize {
    for ch in &mut s[..len] {
        *ch = match *ch {
            'á' => 'a',
            'ë' | 'é' => 'e',
            'í' => 'i',
            'ó' | 'ő' | 'õ' | 'ö' => 'o',
            'ú' | 'ű' | 'ũ' | 'û' | 'ü' => 'u',
            other => other,
        };
    }
    let len = hungarian_remove_case(s, len);
    let len = hungarian_remove_possessive(s, len);
    let len = hungarian_remove_plural(s, len);
    if len > 3 && matches!(s[len - 1], 'a' | 'e' | 'i' | 'o') {
        len - 1
    } else {
        len
    }
}

/// `german_stem` (`GermanStemFilter` over the classic `GermanStemmer`): lowercases the term and
/// leaves it as is when it holds anything but letters.
pub fn german_classic_stem(word: &str) -> Option<String> {
    let term = word.to_lowercase();
    if !term.chars().all(char::is_alphabetic) {
        return Some(term);
    }
    let mut b: Vec<char> = term.chars().collect();
    let subst = german_substitute(&mut b);
    german_strip(&mut b, subst);
    if b.len() > 5 && b[b.len() - 5..] == ['e', 'r', 'i', 'n', '*'] {
        b.pop();
        german_strip(&mut b, subst);
    }
    if b.last() == Some(&'z') {
        let last = b.len() - 1;
        b[last] = 'x';
    }
    german_resubstitute(&mut b);
    if b.len() > 4 {
        for c in 0..b.len() - 3 {
            if b[c..c + 4] == ['g', 'e', 'g', 'e'] {
                b.drain(c..c + 2);
                break;
            }
        }
    }
    Some(b.into_iter().collect())
}

fn german_strip(b: &mut Vec<char>, subst: usize) {
    while b.len() > 3 {
        let n = b.len();
        let tail2 = [b[n - 2], b[n - 1]];
        if (n + subst > 5 && tail2 == ['n', 'd'])
            || (n + subst > 4 && (tail2 == ['e', 'm'] || tail2 == ['e', 'r']))
        {
            b.truncate(n - 2);
        } else if matches!(b[n - 1], 'e' | 's' | 'n' | 't') {
            b.truncate(n - 1);
        } else {
            break;
        }
    }
}

fn german_substitute(b: &mut Vec<char>) -> usize {
    let mut subst = 0;
    let mut c = 0;
    while c < b.len() {
        if c > 0 && b[c] == b[c - 1] {
            b[c] = '*';
        } else if b[c] == 'ä' {
            b[c] = 'a';
        } else if b[c] == 'ö' {
            b[c] = 'o';
        } else if b[c] == 'ü' {
            b[c] = 'u';
        } else if b[c] == 'ß' {
            b[c] = 's';
            b.insert(c + 1, 's');
            subst += 1;
        }
        if c + 1 < b.len() {
            if c + 2 < b.len() && b[c] == 's' && b[c + 1] == 'c' && b[c + 2] == 'h' {
                b[c] = '$';
                b.drain(c + 1..c + 3);
                subst += 2;
            } else {
                let pair = match (b[c], b[c + 1]) {
                    ('c', 'h') => Some('§'),
                    ('e', 'i') => Some('%'),
                    ('i', 'e') => Some('&'),
                    ('i', 'g') => Some('#'),
                    ('s', 't') => Some('!'),
                    _ => None,
                };
                if let Some(m) = pair {
                    b[c] = m;
                    b.remove(c + 1);
                    subst += 1;
                }
            }
        }
        c += 1;
    }
    subst
}

fn german_resubstitute(b: &mut Vec<char>) {
    let mut c = 0;
    while c < b.len() {
        let expand: Option<(char, &[char])> = match b[c] {
            '*' => {
                let prev = b[c - 1];
                b[c] = prev;
                None
            }
            '$' => Some(('s', &['c', 'h'])),
            '§' => Some(('c', &['h'])),
            '%' => Some(('e', &['i'])),
            '&' => Some(('i', &['e'])),
            '#' => Some(('i', &['g'])),
            '!' => Some(('s', &['t'])),
            _ => None,
        };
        if let Some((first, rest)) = expand {
            b[c] = first;
            for (k, ch) in rest.iter().enumerate() {
                b.insert(c + 1 + k, *ch);
            }
        }
        c += 1;
    }
}
