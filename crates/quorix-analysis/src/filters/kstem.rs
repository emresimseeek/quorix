//! The Krovetz stemmer as Lucene 10.6.0 has it (`KStemmer.java`). The license of the
//! algorithm and of its word list is in `THIRD_PARTY_NOTICES.md`.

use std::collections::HashMap;
use std::sync::OnceLock;

/// One word per line: `word`, `word root`, or `!word` for a word that is its own root
/// but does not stop a suffix from being removed.
static WORDS: &str = include_str!("kstem_words.txt");

/// Words of this length and longer are not stemmed.
const MAX_WORD_LEN: usize = 50;

#[derive(Clone, Copy)]
struct Entry {
    root: Option<&'static str>,
    exception: bool,
}

fn dictionary() -> &'static HashMap<&'static [u8], Entry> {
    static DICTIONARY: OnceLock<HashMap<&'static [u8], Entry>> = OnceLock::new();
    DICTIONARY.get_or_init(|| {
        WORDS
            .lines()
            .map(|line| {
                let (word, root, exception) = match line.strip_prefix('!') {
                    Some(word) => (word, Some(word), true),
                    None => match line.split_once(' ') {
                        Some((word, root)) => (word, Some(root), false),
                        None => (line, None, false),
                    },
                };
                (word.as_bytes(), Entry { root, exception })
            })
            .collect()
    })
}

/// The stem of a lowercase word; `None` when the word stays as it is.
pub(crate) fn stem(term: &str) -> Option<String> {
    if !(3..MAX_WORD_LEN).contains(&term.len()) {
        return None;
    }
    if let Some(entry) = dictionary().get(term.as_bytes()) {
        return entry.root.map(str::to_string);
    }
    if !term.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    let mut word = Word::new(term.as_bytes());
    word.stem();
    Some(match word.matched.and_then(|entry| entry.root) {
        Some(root) => root.to_string(),
        None => String::from_utf8_lossy(&word.buf[..word.len]).into_owned(),
    })
}

/// The word while its endings are removed. Like the original it keeps the letters
/// behind `len`, and the positions are signed.
struct Word {
    buf: [u8; MAX_WORD_LEN + 14],
    len: usize,
    /// Index of the last letter of the stem.
    j: i32,
    /// Index of the last letter of the word.
    k: i32,
    matched: Option<Entry>,
}

impl Word {
    fn new(term: &[u8]) -> Self {
        let mut buf = [0; MAX_WORD_LEN + 14];
        buf[..term.len()].copy_from_slice(term);
        Word {
            buf,
            len: term.len(),
            j: 0,
            k: term.len() as i32 - 1,
            matched: None,
        }
    }

    fn stem(&mut self) {
        let steps: [fn(&mut Word); 8] = [
            Word::plural,
            Word::past_tense,
            Word::aspect,
            Word::ity_endings,
            Word::ness_endings,
            Word::ion_endings,
            Word::er_and_or_endings,
            Word::ly_endings,
        ];
        for step in steps {
            step(self);
            if self.matched.is_some() {
                return;
            }
        }
        self.al_endings();
        if self.matched.is_some() {
            return;
        }
        // The original looks the word up here, and stops after the next step when
        // it is found.
        self.word_in_dict();
        let steps: [fn(&mut Word); 7] = [
            Word::ive_endings,
            Word::ize_endings,
            Word::ment_endings,
            Word::ble_endings,
            Word::ism_endings,
            Word::ic_endings,
            Word::ncy_endings,
        ];
        for step in steps {
            step(self);
            if self.matched.is_some() {
                return;
            }
        }
        self.nce_endings();
    }

    fn at(&self, i: i32) -> u8 {
        self.buf.get(i as usize).copied().unwrap_or(0)
    }

    fn set(&mut self, i: i32, c: u8) {
        if let Some(slot) = self.buf.get_mut(i as usize) {
            *slot = c;
        }
    }

    fn set_len(&mut self, len: i32) {
        self.len = (len.max(0) as usize).min(self.buf.len());
    }

    fn push(&mut self, c: u8) {
        self.set(self.len as i32, c);
        self.set_len(self.len as i32 + 1);
    }

    fn append(&mut self, s: &str) {
        for c in s.bytes() {
            self.push(c);
        }
    }

    fn lookup(&mut self) -> bool {
        self.matched = dictionary().get(&self.buf[..self.len]).copied();
        self.matched.is_some()
    }

    fn word_in_dict(&mut self) -> Option<Entry> {
        if self.matched.is_some() {
            return self.matched;
        }
        let entry = dictionary().get(&self.buf[..self.len]).copied();
        if entry.is_some_and(|entry| !entry.exception) {
            self.matched = entry;
        }
        entry
    }

    fn is_cons(&self, index: i32) -> bool {
        match self.at(index) {
            b'a' | b'e' | b'i' | b'o' | b'u' => false,
            b'y' if index > 0 => !self.is_cons(index - 1),
            _ => true,
        }
    }

    fn double_c(&self, i: i32) -> bool {
        i >= 1 && self.at(i) == self.at(i - 1) && self.is_cons(i)
    }

    fn vowel_in_stem(&self) -> bool {
        (0..self.j + 1).any(|i| !self.is_cons(i))
    }

    fn ends_in(&mut self, suffix: &str) -> bool {
        let s = suffix.as_bytes();
        let n = s.len() as i32;
        if n > self.k {
            return false;
        }
        // Short endings leave `j` alone when they do not match, the long ones set it
        // to the last letter.
        if n > 4 {
            self.j = self.k;
        }
        let start = self.len as i32 - n;
        let from = if n > 4 { start } else { self.k + 1 - n };
        if (0..n).any(|i| self.at(from + i) != s[i as usize]) {
            return false;
        }
        self.j = from - 1;
        true
    }

    fn plural(&mut self) {
        if self.at(self.k) != b's' {
            return;
        }
        if self.ends_in("ies") {
            self.set_len(self.j + 3);
            self.k -= 1;
            if self.lookup() {
                return;
            }
            self.k += 1;
            self.push(b's');
            self.set_len(self.j + 1);
            self.push(b'y');
            self.k = self.j + 1;
            self.lookup();
        } else if self.ends_in("es") {
            self.set_len(self.j + 2);
            self.k -= 1;
            let try_e = self.j > 0 && !(self.at(self.j) == b's' && self.at(self.j - 1) == b's');
            if try_e && self.lookup() {
                return;
            }
            self.set_len(self.j + 1);
            self.k -= 1;
            if self.lookup() {
                return;
            }
            self.push(b'e');
            self.k += 1;
            if !try_e {
                self.lookup();
            }
        } else if self.len > 3 && self.at(self.k - 1) != b's' && !self.ends_in("ous") {
            self.set_len(self.k);
            self.k -= 1;
            self.lookup();
        }
    }

    fn past_tense(&mut self) {
        if self.len <= 4 {
            return;
        }
        if self.ends_in("ied") {
            self.set_len(self.j + 3);
            self.k -= 1;
            if self.lookup() {
                return;
            }
            self.k += 1;
            self.push(b'd');
            self.set_len(self.j + 1);
            self.push(b'y');
            self.k = self.j + 1;
            self.lookup();
            return;
        }
        if !(self.ends_in("ed") && self.vowel_in_stem()) {
            return;
        }
        self.set_len(self.j + 2);
        self.k = self.j + 1;
        if self.word_in_dict().is_some_and(|entry| !entry.exception) {
            return;
        }
        self.set_len(self.j + 1);
        self.k = self.j;
        if self.lookup() {
            return;
        }
        if self.double_c(self.k) {
            self.set_len(self.k);
            self.k -= 1;
            if self.lookup() {
                return;
            }
            self.push(self.at(self.k));
            self.k += 1;
            self.lookup();
            return;
        }
        if self.at(0) == b'u' && self.at(1) == b'n' {
            self.push(b'e');
            self.push(b'd');
            self.k += 2;
            return;
        }
        self.set_len(self.j + 1);
        self.push(b'e');
        self.k = self.j + 1;
    }

    fn aspect(&mut self) {
        if self.len <= 5 || !(self.ends_in("ing") && self.vowel_in_stem()) {
            return;
        }
        self.set(self.j + 1, b'e');
        self.set_len(self.j + 2);
        self.k = self.j + 1;
        if self.word_in_dict().is_some_and(|entry| !entry.exception) {
            return;
        }
        self.set_len(self.k);
        self.k -= 1;
        if self.lookup() {
            return;
        }
        if self.double_c(self.k) {
            self.k -= 1;
            self.set_len(self.k + 1);
            if self.lookup() {
                return;
            }
            self.push(self.at(self.k));
            self.k += 1;
            self.lookup();
            return;
        }
        if self.j > 0 && self.is_cons(self.j) && self.is_cons(self.j - 1) {
            self.k = self.j;
            self.set_len(self.k + 1);
            return;
        }
        self.set_len(self.j + 1);
        self.push(b'e');
        self.k = self.j + 1;
    }

    fn ity_endings(&mut self) {
        let old_k = self.k;
        if !self.ends_in("ity") {
            return;
        }
        self.set_len(self.j + 1);
        self.k = self.j;
        if self.lookup() {
            return;
        }
        self.push(b'e');
        self.k = self.j + 1;
        if self.lookup() {
            return;
        }
        self.set(self.j + 1, b'i');
        self.append("ty");
        self.k = old_k;
        let before = (self.j > 0).then(|| (self.at(self.j - 1), self.at(self.j)));
        if before == Some((b'i', b'l')) {
            self.set_len(self.j - 1);
            self.append("le");
            self.k = self.j;
            self.lookup();
            return;
        }
        if before == Some((b'i', b'v')) {
            self.set_len(self.j + 1);
            self.push(b'e');
            self.k = self.j + 1;
            self.lookup();
            return;
        }
        if before == Some((b'a', b'l')) {
            self.set_len(self.j + 1);
            self.k = self.j;
            self.lookup();
            return;
        }
        if self.lookup() {
            return;
        }
        self.set_len(self.j + 1);
        self.k = self.j;
    }

    fn nce_endings(&mut self) {
        let old_k = self.k;
        if !self.ends_in("nce") {
            return;
        }
        let c = self.at(self.j);
        if c != b'e' && c != b'a' {
            return;
        }
        self.set_len(self.j);
        self.push(b'e');
        self.k = self.j;
        if self.lookup() {
            return;
        }
        self.set_len(self.j);
        self.k = self.j - 1;
        if self.lookup() {
            return;
        }
        self.push(c);
        self.append("nce");
        self.k = old_k;
    }

    fn ness_endings(&mut self) {
        if self.ends_in("ness") {
            self.set_len(self.j + 1);
            self.k = self.j;
            if self.at(self.j) == b'i' {
                self.set(self.j, b'y');
            }
            self.lookup();
        }
    }

    fn ism_endings(&mut self) {
        if self.ends_in("ism") {
            self.set_len(self.j + 1);
            self.k = self.j;
            self.lookup();
        }
    }

    fn ment_endings(&mut self) {
        let old_k = self.k;
        if self.ends_in("ment") {
            self.set_len(self.j + 1);
            self.k = self.j;
            if self.lookup() {
                return;
            }
            self.append("ment");
            self.k = old_k;
        }
    }

    fn ize_endings(&mut self) {
        let old_k = self.k;
        if !self.ends_in("ize") {
            return;
        }
        self.set_len(self.j + 1);
        self.k = self.j;
        if self.lookup() {
            return;
        }
        self.push(b'i');
        if self.double_c(self.j) {
            self.set_len(self.j);
            self.k = self.j - 1;
            if self.lookup() {
                return;
            }
            self.push(self.at(self.j - 1));
        }
        self.set_len(self.j + 1);
        self.push(b'e');
        self.k = self.j + 1;
        if self.lookup() {
            return;
        }
        self.set_len(self.j + 1);
        self.append("ize");
        self.k = old_k;
    }

    fn ncy_endings(&mut self) {
        if !self.ends_in("ncy") || !matches!(self.at(self.j), b'e' | b'a') {
            return;
        }
        self.set(self.j + 2, b't');
        self.set_len(self.j + 3);
        self.k = self.j + 2;
        if self.lookup() {
            return;
        }
        self.set(self.j + 2, b'c');
        self.push(b'e');
        self.k = self.j + 3;
        self.lookup();
    }

    fn ble_endings(&mut self) {
        let old_k = self.k;
        if !self.ends_in("ble") {
            return;
        }
        let c = self.at(self.j);
        if c != b'a' && c != b'i' {
            return;
        }
        self.set_len(self.j);
        self.k = self.j - 1;
        if self.lookup() {
            return;
        }
        if self.double_c(self.k) {
            self.set_len(self.k);
            self.k -= 1;
            if self.lookup() {
                return;
            }
            self.k += 1;
            self.push(self.at(self.k - 1));
        }
        self.set_len(self.j);
        self.push(b'e');
        self.k = self.j;
        if self.lookup() {
            return;
        }
        self.set_len(self.j);
        self.append("ate");
        self.k = self.j + 2;
        if self.lookup() {
            return;
        }
        self.set_len(self.j);
        self.push(c);
        self.append("ble");
        self.k = old_k;
    }

    fn ic_endings(&mut self) {
        if !self.ends_in("ic") {
            return;
        }
        self.set_len(self.j + 3);
        self.append("al");
        self.k = self.j + 4;
        if self.lookup() {
            return;
        }
        self.set(self.j + 1, b'y');
        self.set_len(self.j + 2);
        self.k = self.j + 1;
        if self.lookup() {
            return;
        }
        self.set(self.j + 1, b'e');
        if self.lookup() {
            return;
        }
        self.set_len(self.j + 1);
        self.k = self.j;
        if self.lookup() {
            return;
        }
        self.append("ic");
        self.k = self.j + 2;
    }

    fn ion_endings(&mut self) {
        let old_k = self.k;
        if !self.ends_in("ion") {
            return;
        }
        if self.ends_in("ization") {
            self.set_len(self.j + 3);
            self.push(b'e');
            self.k = self.j + 3;
            self.lookup();
            return;
        }
        if self.ends_in("ition") {
            self.set_len(self.j + 1);
            self.push(b'e');
            self.k = self.j + 1;
            if self.lookup() {
                return;
            }
            self.set_len(self.j + 1);
            self.append("ition");
            self.k = old_k;
        } else if self.ends_in("ation") {
            self.set_len(self.j + 3);
            self.push(b'e');
            self.k = self.j + 3;
            if self.lookup() {
                return;
            }
            self.set_len(self.j + 1);
            self.push(b'e');
            self.k = self.j + 1;
            if self.lookup() {
                return;
            }
            self.set_len(self.j + 1);
            self.k = self.j;
            if self.lookup() {
                return;
            }
            self.set_len(self.j + 1);
            self.append("ation");
            self.k = old_k;
        }
        if self.ends_in("ication") {
            self.set_len(self.j + 1);
            self.push(b'y');
            self.k = self.j + 1;
            if self.lookup() {
                return;
            }
            self.set_len(self.j + 1);
            self.append("ication");
            self.k = old_k;
        }
        self.j = self.k - 3;
        self.set_len(self.j + 1);
        self.push(b'e');
        self.k = self.j + 1;
        if self.lookup() {
            return;
        }
        self.set_len(self.j + 1);
        self.k = self.j;
        if self.lookup() {
            return;
        }
        self.set_len(self.j + 1);
        self.append("ion");
        self.k = old_k;
    }

    fn er_and_or_endings(&mut self) {
        let old_k = self.k;
        if self.at(self.k) != b'r' {
            return;
        }
        if self.ends_in("izer") {
            self.set_len(self.j + 4);
            self.k = self.j + 3;
            self.lookup();
            return;
        }
        if !(self.ends_in("er") || self.ends_in("or")) {
            return;
        }
        let c = self.at(self.j + 1);
        if self.double_c(self.j) {
            self.set_len(self.j);
            self.k = self.j - 1;
            if self.lookup() {
                return;
            }
            self.push(self.at(self.j - 1));
        }
        if self.at(self.j) == b'i' {
            self.set(self.j, b'y');
            self.set_len(self.j + 1);
            self.k = self.j;
            if self.lookup() {
                return;
            }
            self.set(self.j, b'i');
            self.push(b'e');
        }
        if self.at(self.j) == b'e' {
            self.set_len(self.j);
            self.k = self.j - 1;
            if self.lookup() {
                return;
            }
            self.push(b'e');
        }
        self.set_len(self.j + 2);
        self.k = self.j + 1;
        if self.lookup() {
            return;
        }
        self.set_len(self.j + 1);
        self.k = self.j;
        if self.lookup() {
            return;
        }
        self.push(b'e');
        self.k = self.j + 1;
        if self.lookup() {
            return;
        }
        self.set_len(self.j + 1);
        self.push(c);
        self.push(b'r');
        self.k = old_k;
    }

    fn ly_endings(&mut self) {
        let old_k = self.k;
        if !self.ends_in("ly") {
            return;
        }
        self.set(self.j + 2, b'e');
        if self.lookup() {
            return;
        }
        self.set(self.j + 2, b'y');
        self.set_len(self.j + 1);
        self.k = self.j;
        if self.lookup() {
            return;
        }
        if self.j > 0 && self.at(self.j - 1) == b'a' && self.at(self.j) == b'l' {
            return;
        }
        self.append("ly");
        self.k = old_k;
        if self.j > 0 && self.at(self.j - 1) == b'a' && self.at(self.j) == b'b' {
            self.set(self.j + 2, b'e');
            self.k = self.j + 2;
            return;
        }
        if self.at(self.j) == b'i' {
            self.set_len(self.j);
            self.push(b'y');
            self.k = self.j;
            if self.lookup() {
                return;
            }
            self.set_len(self.j);
            self.append("ily");
            self.k = old_k;
        }
        self.set_len(self.j + 1);
        self.k = self.j;
    }

    fn al_endings(&mut self) {
        let old_k = self.k;
        if self.len < 4 || !self.ends_in("al") {
            return;
        }
        self.set_len(self.j + 1);
        self.k = self.j;
        if self.lookup() {
            return;
        }
        if self.double_c(self.j) {
            self.set_len(self.j);
            self.k = self.j - 1;
            if self.lookup() {
                return;
            }
            self.push(self.at(self.j - 1));
        }
        self.set_len(self.j + 1);
        self.push(b'e');
        self.k = self.j + 1;
        if self.lookup() {
            return;
        }
        self.set_len(self.j + 1);
        self.append("um");
        self.k = self.j + 2;
        if self.lookup() {
            return;
        }
        self.set_len(self.j + 1);
        self.append("al");
        self.k = old_k;
        if self.j > 0 && self.at(self.j - 1) == b'i' && self.at(self.j) == b'c' {
            self.set_len(self.j - 1);
            self.k = self.j - 2;
            if self.lookup() {
                return;
            }
            self.set_len(self.j - 1);
            self.push(b'y');
            self.k = self.j - 1;
            if self.lookup() {
                return;
            }
            self.set_len(self.j - 1);
            self.append("ic");
            self.k = self.j;
            self.lookup();
            return;
        }
        if self.at(self.j) == b'i' {
            self.set_len(self.j);
            self.k = self.j - 1;
            if self.lookup() {
                return;
            }
            self.append("ial");
            self.k = old_k;
            self.lookup();
        }
    }

    fn ive_endings(&mut self) {
        let old_k = self.k;
        if !self.ends_in("ive") {
            return;
        }
        self.set_len(self.j + 1);
        self.k = self.j;
        if self.lookup() {
            return;
        }
        self.push(b'e');
        self.k = self.j + 1;
        if self.lookup() {
            return;
        }
        self.set_len(self.j + 1);
        self.append("ive");
        if self.j > 0 && self.at(self.j - 1) == b'a' && self.at(self.j) == b't' {
            self.set(self.j - 1, b'e');
            self.set_len(self.j);
            self.k = self.j - 1;
            if self.lookup() {
                return;
            }
            self.set_len(self.j - 1);
            if self.lookup() {
                return;
            }
            self.append("ative");
            self.k = old_k;
        }
        self.set(self.j + 2, b'o');
        self.set(self.j + 3, b'n');
        if self.lookup() {
            return;
        }
        self.set(self.j + 2, b'v');
        self.set(self.j + 3, b'e');
        self.k = old_k;
    }
}

#[cfg(test)]
mod tests {
    use super::stem;

    fn stemmed(word: &str) -> String {
        stem(word).unwrap_or_else(|| word.to_string())
    }

    #[test]
    fn words_of_the_dictionary_stay() {
        for word in ["running", "dogs", "news", "is", "children"] {
            assert_eq!(stemmed(word), word);
        }
    }

    #[test]
    fn a_suffix_goes_only_when_a_word_is_left() {
        for (word, expected) in [
            ("jumping", "jump"),
            ("calories", "calorie"),
            ("backfilled", "backfill"),
            ("generalization", "generalization"),
            ("Running", "Running"),
            ("it's", "it's"),
        ] {
            assert_eq!(stemmed(word), expected, "{word}");
        }
    }
}
